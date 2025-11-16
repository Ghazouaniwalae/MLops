import os
from modules import prepare_data, train_model, evaluate_model, save_model, load_model

MODEL_PATH = "xgb_model.pkl"




def main():
    X, Y = prepare_data()

    if os.path.exists(MODEL_PATH):
        print("Loading saved model...")
        best_model, scaler = load_model(MODEL_PATH)   # <-- load instead of train
    else:
        print("Training model...")
        best_model, scaler = train_model(X, Y)
        save_model(best_model, scaler, MODEL_PATH)

    evaluate_model(best_model, X, Y, scaler)

if __name__ == "__main__":
    main()
