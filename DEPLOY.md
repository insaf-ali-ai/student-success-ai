# Deploying online (no installation on your own computer)

Use this when your Windows PC blocks Python libraries ("Application Control policy has blocked this file") or when
you want other people to open the app with a link.

## Option A: Streamlit Community Cloud (free, easiest)
1. Create a free account at https://github.com and click **New repository** (name: `student-success-ai`, Public).
2. Click **uploading an existing file**. Drag in the **contents** of this folder (not the zip): `app.py`, `api.py`,
   `requirements.txt`, `student_success`, `models`, `data`, `sample_data`, `reports`, `scripts`, `tests`, `.streamlit`,
   `.github`, `README.md`, `LICENSE`. Commit the changes.
3. Open https://share.streamlit.io, sign in with GitHub, click **Create app**, choose the repository, branch `main`,
   main file `app.py`.
4. In **Advanced settings** choose **Python 3.12** and open **Secrets**. Add `APP_PASSWORD = "choose-a-strong-password"` to
   require a password.
5. Click **Deploy**. After a few minutes you get a link such as `https://your-name-student-success.streamlit.app`.

Notes: free hosting restarts regularly, so the case database (`history.db`) can reset. For permanent storage use
Docker on a small server (Option C) or connect a managed database.

## Option B: Hugging Face Spaces
Create a new **Streamlit** Space and upload the same files.

## Option C: Docker (your own server, school server or cloud VM)
```
docker compose up --build
```
App: http://localhost:8501   REST API: http://localhost:8000/docs
Set `APP_PASSWORD` and `API_KEY` as environment variables for protection.

## Signing in with roles (optional)
```
python scripts/create_user.py alice --role advisor
python scripts/create_user.py head --role admin
```
Roles: **admin** (everything and the audit log), **advisor** (score, create and edit cases), **viewer** (read-only).
When `users.json` exists the app asks everyone to sign in.
