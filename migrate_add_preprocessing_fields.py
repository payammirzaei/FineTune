"""Migration script to add source_image_id and dataset_version_id to Image table."""
import sqlite3
from pathlib import Path

# Path to the database
db_path = Path("instance/app.db")

if not db_path.exists():
    print(f"Database not found at {db_path}")
    print("The database will be created automatically when you run the app.")
    exit(0)

print(f"Connecting to database at {db_path}...")
conn = sqlite3.connect(str(db_path))
cursor = conn.cursor()

# Check if columns already exist
cursor.execute("PRAGMA table_info(image)")
columns = [row[1] for row in cursor.fetchall()]

if "source_image_id" in columns and "dataset_version_id" in columns:
    print("Columns already exist. Migration not needed.")
    conn.close()
    exit(0)

# Add source_image_id column
if "source_image_id" not in columns:
    print("Adding source_image_id column...")
    try:
        cursor.execute("ALTER TABLE image ADD COLUMN source_image_id INTEGER")
        cursor.execute("ALTER TABLE image ADD COLUMN dataset_version_id INTEGER")
        conn.commit()
        print("✓ Successfully added source_image_id and dataset_version_id columns")
    except sqlite3.OperationalError as e:
        print(f"Error adding columns: {e}")
        conn.rollback()
        conn.close()
        exit(1)
else:
    # Only add dataset_version_id if source_image_id exists
    if "dataset_version_id" not in columns:
        print("Adding dataset_version_id column...")
        try:
            cursor.execute("ALTER TABLE image ADD COLUMN dataset_version_id INTEGER")
            conn.commit()
            print("✓ Successfully added dataset_version_id column")
        except sqlite3.OperationalError as e:
            print(f"Error adding column: {e}")
            conn.rollback()
            conn.close()
            exit(1)

conn.close()
print("Migration completed successfully!")

