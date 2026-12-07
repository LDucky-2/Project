# Run once while online to download the E5 model and save it locally for offline use
from sentence_transformers import SentenceTransformer
E5_MODEL_NAME = "intfloat/multilingual-e5-small"
e5_model = SentenceTransformer(E5_MODEL_NAME)
e5_model.save("./local_e5_model")