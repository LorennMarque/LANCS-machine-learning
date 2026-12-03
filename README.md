# Forest cover type

Put `covtype-10.csv` in the `data/` folder, or next to `main.py`. Do not include the CSV in the zip.

```bash
pip install -r requirements.txt
python main.py
```

`main.py` trains the reported models and saves the loss and accuracy plots in `figures/`.

The grid search is a separate file, so it does not run with `main.py`:

```bash
python hyperparameter_search.py
```

That search trains 216 models for 50 epochs.
