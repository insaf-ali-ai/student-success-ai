"""Create or update a user. Usage: python scripts/create_user.py alice --role advisor"""
import argparse
import getpass
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from student_success import auth  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("username")
ap.add_argument("--role", choices=auth.ROLES, default="advisor")
args = ap.parse_args()
pw = getpass.getpass("Password: ")
if len(pw) < 8 or pw != getpass.getpass("Repeat password: "):
    sys.exit("Passwords must match and be at least 8 characters.")
users = auth.load_users()
users[args.username] = {"hash": auth.hash_password(pw), "role": args.role}
auth.USERS_PATH.write_text(json.dumps(users, indent=2))
print(f"Saved {args.username} ({args.role}) to {auth.USERS_PATH.name}")
