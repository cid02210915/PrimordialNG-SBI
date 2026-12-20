import argparse
from pathlib import Path

import numpy as np
import healpy as hp
import torch
from torch import nn

from deepsphere.layers.chebyshev import SphericalChebConv
from deepsphere.layers.samplings.healpix_pool_unpool import HealpixAvgPool
from deepsphere.utils.laplacian_funcs import get_healpix_laplacians

from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform


# ============================================================
# 1. Configuration
# ============================================================

BASE = Path("/data/xl691/kSZCeell_sbi/training_scaling")
MAP = BASE / "map_cnn_h200_seed103"
SOURCE = BASE / "both"

NSIDE = 16
NPIX = 3072
NCHANNELS = 16

CONV_CHANNELS = [32, 64]
KERNEL_SIZE = 3

SEED = 103
NTEST = 2000
NSAMPLES = 6000
LR = 5e-4


# ============================================================
# 2. Data preparation
# ============================================================

def nested_indices():
    nested = np.arange(NPIX)
    x, y, face = hp.pix2xyf(NSIDE, nested, nest=True)

    return (
        (face // 4 * NSIDE + y) * (4 * NSIDE)
        + face % 4 * NSIDE + x
    )


def channel_statistics(x):
    total = np.zeros(NCHANNELS)
    total_sq = np.zeros(NCHANNELS)

    for i in range(0, len(x), 128):
        block = x[i:i+128].astype(np.float64)
        total += block.sum(axis=(0, 2, 3))
        total_sq += (block**2).sum(axis=(0, 2, 3))

    count = len(x) * NPIX
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0))
    std[std == 0] = 1

    return mean, std


# ============================================================
# 3. Spherical embedding
# ============================================================

class ChebConv(SphericalChebConv):
    # Preserve Laplacian buffers for SBI checkpoint loading.
    state_dict = nn.Module.state_dict


class DeepSphereEmbedding(nn.Module):

    def __init__(self, variant, output_dim, mean, std):
        super().__init__()

        self.variant = variant

        self.register_buffer(
            "indices", torch.tensor(nested_indices(), dtype=torch.long)
        )
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32)
        )

        # Fixed graph Laplacians
        L4, L8, L16 = get_healpix_laplacians(
            nodes=NPIX,
            depth=3,
            laplacian_type="normalized"
        )

        c1, c2 = CONV_CHANNELS

        self.conv1 = ChebConv(NCHANNELS, c1, L16, KERNEL_SIZE)
        self.conv2 = ChebConv(c1, c2, L8, KERNEL_SIZE)

        self.pool = HealpixAvgPool()
        self.activation = nn.ReLU()

        if variant == "cnn":
            self.output = nn.Linear(192 * c2, output_dim)

        else:
            self.output = ChebConv(c2, output_dim, L4, KERNEL_SIZE)

    def forward(self, x):

        # Cartesian storage -> HEALPix NESTED ordering
        x = x.reshape(-1, NCHANNELS, NPIX)
        x = x[:, :, self.indices].transpose(1, 2)

        # Per-channel standardisation
        x = (x - self.mean) / self.std

        # Shared spherical convolutional layers
        x = self.pool(self.activation(self.conv1(x)))
        x = self.pool(self.activation(self.conv2(x)))

        if self.variant == "cnn":
            return self.output(x.flatten(start_dim=1))

        # FCN: final convolution + global average pooling
        return self.output(x).mean(dim=1)


# ============================================================
# 4. Training and posterior evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["cnn", "fcn"], required=True)
    parser.add_argument("--ntrain", type=int, default=20000)
    parser.add_argument("--output-dim", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    assert 1 <= args.ntrain <= 240000

    # Load existing maps without duplicating the dataset
    assert (MAP / "train_maps.complete").exists()
    assert (MAP / "test_maps.complete").exists()

    n = 8 if args.check else args.ntrain

    x_train = np.load(MAP / "train_maps.npy", mmap_mode="c")[:n]
    x_test = np.load(MAP / "test_maps.npy", mmap_mode="c")

    theta_train = np.load(SOURCE / "train_theta.npy")[:n]
    theta_test = np.load(SOURCE / "test_theta.npy")

    assert x_train.shape == (n, 16, 48, 64)
    assert x_test.shape == (NTEST, 16, 48, 64)
    assert theta_train.shape == (n, 2)
    assert theta_test.shape == (NTEST, 2)

    mean, std = channel_statistics(x_train)

    embedding = DeepSphereEmbedding(
        args.variant, args.output_dim, mean, std
    )

    x_train = torch.from_numpy(x_train)
    x_test = torch.from_numpy(x_test)
    theta_train = torch.tensor(theta_train, dtype=torch.float32)

    # Check forward and backward propagation
    z = embedding(x_train[:2])

    assert z.shape == (2, args.output_dim)
    assert torch.isfinite(z).all()

    if args.check:
        z.square().mean().backward()
        embedding.load_state_dict(embedding.state_dict())
        print("CHECK PASSED:", tuple(z.shape))
        return

    del z

    # Separate output directories
    out = (
        BASE / "map_deepsphere" / args.variant
        / f"N{args.ntrain}_seed{SEED}_dim{args.output_dim}"
    )

    out.mkdir(parents=True, exist_ok=True)

    if (out / "RUN_COMPLETED.txt").exists():
        print("Already completed:", out)
        return

    checkpoint = out / "posterior.pt"

    if checkpoint.exists():

        posterior = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )

    else:

        prior = BoxUniform(
            low=torch.tensor([-5.0, 0.495]),
            high=torch.tensor([5.0, 0.505])
        )

        builder = posterior_nn(
            model="maf",
            embedding_net=embedding,
            hidden_features=200,
            num_transforms=5,
            z_score_x="none"
        )

        inference = NPE(prior=prior, density_estimator=builder)

        net = inference.append_simulations(
            theta_train, x_train
        ).train(learning_rate=LR)

        posterior = inference.build_posterior(net)
        torch.save(posterior, checkpoint)

    # Evaluate the same 2000 held-out skies
    samples = np.empty((NTEST, NSAMPLES, 2), dtype=np.float32)

    for i in range(NTEST):

        samples[i] = posterior.sample(
            (NSAMPLES,),
            x=x_test[i:i+1],
            show_progress_bars=False
        ).detach().cpu().numpy()

        if (i + 1) % 50 == 0:
            print(f"Inferred {i+1}/{NTEST}", flush=True)

    np.savez(
        out / "posterior_samples.npz",
        samples=samples,
        theta_true=theta_test
    )

    std = samples.std(axis=1, ddof=1)

    np.savez(
        out / "std_summary.npz",
        n_train=args.ntrain,
        std_per_sky=std,
        median_std=np.median(std, axis=0)
    )

    (out / "RUN_COMPLETED.txt").write_text("complete\n")

    print("Median posterior std:", np.median(std, axis=0))
    print("RUN COMPLETED:", out)


if __name__ == "__main__":
    main()
