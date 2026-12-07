import numpy as np
import torch
from network import TwoLayerNet


def compare_with_torch(X, y, net, omit_batch_division=False):
    torch.set_default_dtype(torch.float64)
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)

    W1 = torch.tensor(net.W1.T.copy(), requires_grad=True)
    b1 = torch.tensor(net.b1.copy(), requires_grad=True)
    W2 = torch.tensor(net.W2.T.copy(), requires_grad=True)
    b2 = torch.tensor(net.b2.copy(), requires_grad=True)

    hidden = torch.relu(torch.nn.functional.linear(Xt, W1, b1))
    logits = torch.nn.functional.linear(hidden, W2, b2)
    loss_t = torch.nn.functional.cross_entropy(logits, yt)
    loss_t.backward()

    loss_np, grads_np = net.loss_and_gradients(
        X, y, omit_batch_division=omit_batch_division
    )

    grads_t = {
        "W1": W1.grad.detach().numpy().T,
        "b1": b1.grad.detach().numpy(),
        "W2": W2.grad.detach().numpy().T,
        "b2": b2.grad.detach().numpy(),
    }

    print(f"Loss NumPy:   {loss_np:.16g}")
    print(f"Loss PyTorch: {loss_t.item():.16g}")
    print(f"Max |loss diff|: {abs(loss_np - loss_t.item()):.3e}")
    print("\nПорівняння градієнтів NumPy / PyTorch:")
    print(f"{'Параметр':<8} {'Макс. абсолютна різниця':>27} {'Пройдено':>12}")
    for name in ("W1", "b1", "W2", "b2"):
        diff = np.max(np.abs(grads_np[name] - grads_t[name]))
        print(f"{name:<8} {diff:>27.3e} {str(np.isfinite(diff) and diff <= 1e-12):>12}")

    return loss_np, grads_np, grads_t


def numerical_gradient_checks(net, X, y, analytic_grads, eps=1e-6):
    checks = [
        ("W1", (0, 0)),
        ("b1", (0,)),
        ("W2", (0, 0)),
        ("b2", (0,)),
    ]
    params = {"W1": net.W1, "b1": net.b1, "W2": net.W2, "b2": net.b2}

    print("\nЧисельна перевірка центральною різницею:")
    print(f"{'Параметр':<10} {'Backward':>16} {'Чисельна':>16} {'Різниця':>14} {'Пройдено':>12}")
    for name, index in checks:
        param = params[name]
        original = param[index].item()

        param[index] = original + eps
        loss_plus = net.loss(X, y)

        param[index] = original - eps
        loss_minus = net.loss(X, y)

        param[index] = original
        g_num = (loss_plus - loss_minus) / (2.0 * eps)
        g_manual = analytic_grads[name][index]
        diff = abs(g_num - g_manual)
        passed = np.isfinite(diff) and diff <= 1e-7

        print(f"{name}{index!s:<6} {g_manual:>16.9e} {g_num:>16.9e} {diff:>14.3e} {str(passed):>12}")


def run_error_experiment(X, y):
    print("\n=== ЕКСПЕРИМЕНТ ІЗ НАВМИСНОЮ ПОМИЛКОЮ ===")
    print("Прогноз: втрата не зміниться; градієнти масштабуються у N разів;")
    print("звірка з PyTorch і чисельна перевірка мають виявити помилку.")

    net = TwoLayerNet()
    _, grads_wrong, _ = compare_with_torch(
        X, y, net, omit_batch_division=True
    )
    numerical_gradient_checks(net, X, y, grads_wrong)
