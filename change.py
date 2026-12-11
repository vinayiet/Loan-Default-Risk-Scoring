import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri('http://127.0.0.1:5000')
MlflowClient().set_registered_model_alias('loan-default-model', 'champion', version=3)