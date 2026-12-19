# Student Performance

This repository contains two student performance and placement prediction projects:

- `StudentPerformance/` contains the standalone Python project and its datasets.
- `loginofspas/` contains a Flask web app, templates, dataset, and trained model.

To run the Flask app, install its dependencies from `loginofspas/requirements.txt`, set `FLASK_SECRET_KEY` to a long random value, then run `python app.py` from the `loginofspas/` directory. The app creates its SQLite database locally; database files are excluded from Git.