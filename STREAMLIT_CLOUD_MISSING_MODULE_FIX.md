# Streamlit Cloud missing-module deployment fix

## Cause

The dashboard imports `sensitivity_app.service`, but the deployed GitHub repository did not contain the complete `sensitivity_app/` directory at the repository root. The Python package is part of the application source; it is not installed from `requirements.txt`.

## Required repository root

```text
streamlit_app.py
sensitivity_dashboard.py
sensitivity_runner.py
sensitivity_supervisor.py
hvac_v3_engine.py
requirements.txt
runtime.txt
.python-version
configs/
sensitivity_app/
    __init__.py
    common.py
    design.py
    model.py
    postprocess.py
    service.py
    store.py
```

## Deployment

1. Extract the deployment-fixed ZIP locally.
2. Open the extracted folder.
3. Upload **all files and both directories** (`configs` and `sensitivity_app`) to the root of the GitHub repository.
4. In Streamlit Cloud, set the main file to `streamlit_app.py`.
5. Reboot the app.

The ZIP is intentionally root-flat: it does not contain an extra enclosing project directory.
