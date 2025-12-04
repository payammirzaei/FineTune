from app import create_app, db
from app.models import Dataset, Project

app = create_app()


@app.shell_context_processor
def make_shell_context():
    """Pre-load objects when using `flask shell`."""

    return {"db": db, "Dataset": Dataset, "Project": Project}


with app.app_context():
    # Ensure tables exist (safe when adding new models).
    db.create_all()


if __name__ == "__main__":
    # For quick local runs: `python app.py`
    app.run(debug=True)


