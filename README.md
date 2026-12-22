# Handwritten Digit Recognition System
CNN (TensorFlow/Keras) with a Streamlit UI. Test accuracy: 99.00% on 1,200 unseen images.

## Run
Needs Python 3.10 to 3.13.

    pip install -r requirements.txt
    streamlit run app.py

A trained model (`digit_cnn.keras`) is included. To retrain: `python train.py`

## Files
- `app.py`: web app
- `train.py`: model training and evaluation
- `utils.py`: data split and image preprocessing
- `mnist_dataset.csv`: 12,000 balanced MNIST images
- `make_dataset.py`: how the CSV was built
- `requirements.txt`, `Project_Report.pdf`
