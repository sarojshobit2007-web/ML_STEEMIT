# Railway Train Delay Intelligence — Streamlit

A Streamlit application based on the user's Colab notebook.

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app recreates the notebook's synthetic 5,000-row dataset and trains/validates candidate classifiers on first launch if saved model artifacts are not present. It writes `final_train_delay_model.pkl` and `model_metadata.pkl` locally.

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `train_model.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Open https://share.streamlit.io/
3. Create an app from that repository, branch, and `app.py`.
4. Deploy and wait for the initial model training to finish.

## Academic note
The underlying notebook dataset is synthetic, not real railway operations data. The UI clearly discloses this limitation. Do not present predictions as live train status.
