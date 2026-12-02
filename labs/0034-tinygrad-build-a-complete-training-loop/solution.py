# --- cell 1 ---
import numpy as np
from tinygrad import Tensor, TinyJit
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam


def _set_training(flag):
    """Switch tinygrad's training mode on or off.

    Older tinygrad has a class attribute Tensor.training; newer releases (0.12+) use the
    TRAINING context variable instead. Setting whichever exists keeps this working on both.
    """
    if hasattr(Tensor, "training"):
        Tensor.training = flag
    try:
        from tinygrad.helpers import TRAINING
        TRAINING.value = int(flag)
    except ImportError:
        pass


def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    opt = Adam(get_parameters(model), lr=lr)

    def step(xb, yb):
        opt.zero_grad()
        loss = model(xb).sparse_categorical_crossentropy(yb)
        loss.backward()
        opt.step()
        return loss.realize()

    # TinyJit records the kernels of one call and replays them on later calls, skipping the
    # Python graph-building. It needs identical input shapes, so it is used for full batches;
    # the last, smaller batch of an epoch goes through the plain function.
    jit_step = TinyJit(step)

    # Copy the training set to NumPy once: slicing a shuffled batch out of a NumPy array is a
    # cheap memory copy, while indexing a large tinygrad tensor with an index tensor is slow.
    X_np = X_train.numpy()
    y_np = y_train.numpy()
    n = X_np.shape[0]

    history = []
    for epoch in range(1, epochs + 1):
        # ---- training ----
        _set_training(True)
        perm = np.random.permutation(n)                  # new shuffle every epoch
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Tensor(X_np[idx]).realize()
            yb = Tensor(y_np[idx]).realize()
            fn = jit_step if len(idx) == batch_size else step
            # read the loss now: a jitted call reuses its output buffer on the next replay
            total_loss += fn(xb, yb).item() * len(idx)
        train_loss = total_loss / n

        # ---- validation ----
        _set_training(False)
        logits = model(X_val)
        val_loss = logits.sparse_categorical_crossentropy(y_val).item()
        val_accuracy = (logits.argmax(axis=1) == y_val).float().mean().item()

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
        })
    return history