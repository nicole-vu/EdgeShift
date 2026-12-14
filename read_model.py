
import h5py
import numpy as np

def inspect_weights(model_path):
    total = 0
    zeros = 0

    with h5py.File(model_path, "r") as f:
        def inspect(name, obj):
            nonlocal total, zeros

            if isinstance(obj, h5py.Dataset):
                if not np.issubdtype(obj.dtype, np.floating):
                    return

                # Include numeric weight tensors.
                if not any(
                    key in name.lower()
                    for key in ("kernel", "bias")
                ):
                    return

                data = obj[()]
                total += data.size
                zeros += np.count_nonzero(data == 0)

        f["model_weights"].visititems(inspect)

    print(f"\nModel: {model_path}")
    print(f"Weight elements: {total:,}")
    print(f"Zero elements: {zeros:,}")

    if total > 0:
        print(f"Zero fraction: {zeros / total:.2%}")

inspect_weights("resnet.h5")
inspect_weights("resnet_pruned.h5")
