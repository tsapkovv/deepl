import argparse
from data import load_data
from network import TwoLayerNet
from verification import (
    compare_with_torch,
    numerical_gradient_checks,
    run_error_experiment,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment", choices=("correct", "bug"), default="correct",
        help="correct: правильна реалізація; bug: навмисно прибрати /N"
    )
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_data()
    print("Розміри:")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_test: ", X_test.shape, "y_test: ", y_test.shape)

    net = TwoLayerNet()

    if args.experiment == "correct":
        _, grads_np, _ = compare_with_torch(X_train, y_train, net)
        numerical_gradient_checks(net, X_train, y_train, grads_np)
    else:
        run_error_experiment(X_train, y_train)

    print("\nПеревірку завершено.")

if __name__ == "__main__":
    main()
