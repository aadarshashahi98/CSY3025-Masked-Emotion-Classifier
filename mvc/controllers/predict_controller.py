"""Controller: single-image prediction wrapping the underlying inference util."""
from src.inference.predict import predict_image

def predict(filepath: str, model_path: str = 'experiments/artifacts/model.keras', img_size=(224,224)):
    return predict_image(filepath, model_path=model_path, img_size=img_size)
