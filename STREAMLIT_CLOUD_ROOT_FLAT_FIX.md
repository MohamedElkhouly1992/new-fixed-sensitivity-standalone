# Streamlit Cloud root-flat module fix

This release removes the `sensitivity_app/` package-directory dependency. All application modules are placed directly in the GitHub repository root:

- `sensitivity_common.py`
- `sensitivity_design.py`
- `sensitivity_model.py`
- `sensitivity_postprocess.py`
- `sensitivity_service.py`
- `sensitivity_store.py`

The main Streamlit module is `streamlit_app.py`.

## Deployment

1. Extract the ZIP locally.
2. Open the extracted folder.
3. Upload every file and directory inside it to the GitHub repository root.
4. Confirm that `streamlit_app.py`, `sensitivity_service.py`, and `hvac_v3_engine.py` are visible at the same GitHub level.
5. Set the Streamlit Cloud main file to `streamlit_app.py` and reboot.

This version does not require a `sensitivity_app/` folder, so GitHub web-upload folder omissions cannot cause the earlier missing-package error.
