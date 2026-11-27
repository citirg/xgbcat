## Usage

```
pip install -r requirements.txt
python hand_examples.py
python experiments.py breast
python experiments.py diabetes
python experiments.py california
python experiments.py adult
python experiments.py curves
python experiments.py synth
python make_figures.py
```

`experiments.py` writes `res_<name>.json`; `make_figures.py` reads these files, prints the summary tables and writes the figures as PNG. Seeds are fixed.
