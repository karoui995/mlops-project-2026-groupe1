import shutil

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/fraudguard@production")
shutil.rmtree("model", ignore_errors=True)
mlflow.sklearn.save_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])
