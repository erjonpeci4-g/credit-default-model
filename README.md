# Credit Default Model

A small neural network that predicts who will miss their next credit card payment. Group project for the Deep Learning module of the MSc in AI and Data Science, by Erjon Peci, Jon Kutllovci and Senat Zeneli.

Try it in your browser: [erjon.me/credit-default-model](https://erjon.me/credit-default-model)

## Result

On customers kept aside for the test: ROC-AUC 0.776, macro F1 0.706, and F1 0.537 for the customers who default. The final network has 28,997 parameters.

## How it works

A residual feed-forward network in PyTorch with batch normalisation, dropout and a weighted loss, because most customers do pay. The notebook covers the data, the training, the choice of the decision threshold and which features matter most.

## Run it

```
pip install -r requirements.txt
jupyter notebook credit_default_model.ipynb
```

Download [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (30,000 customers in Taiwan, UCI) and save it next to the notebook as `default of credit card clients.xlsx`. Training saves the model that `predict.py` uses.
