## CS3244 Project

### Setup Environment

```
# macOS 
python3 -m venv venv_name
source venv_name/bin/activate

# Windows
python -m venv venv_name
venv_name\Scripts\activate
```

### Install dependencies
```
pip install -r requirements.txt
```

### Data Organization

The ```data/``` folder is git-ignored. Create these locally to match the scripts:

- ```data/raw/```: Drop original datasets here.

- ```data/metadata/```: Place cleaned CSVs here.

