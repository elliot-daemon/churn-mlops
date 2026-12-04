"""Run the steps manually, without Prefect.

Usage: python main.py --train --evaluate --predict
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="train and save model")
    parser.add_argument("--evaluate", action="store_true", help="evaluate saved model")
    parser.add_argument("--predict", action="store_true", help="predict 5 customers")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare_data()
    if args.train:
        save_model(train_model(X_train, y_train))
    if args.evaluate:
        evaluate_model(load_model(), X_test, y_test)
    if args.predict:
        print(predict(load_model(), X_test.head(5)))


if __name__ == "__main__":
    main()
