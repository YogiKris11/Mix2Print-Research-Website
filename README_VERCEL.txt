MIX2PRINT RESEARCH WEBSITE — VERCEL DEPLOYMENT

This version is configured for Vercel Hobby using its Python runtime and FastAPI.

DEPLOY
1. Extract this ZIP.
2. Upload the contents of this folder to a new GitHub repository.
3. In Vercel, choose Add New -> Project and import that GitHub repository.
4. Keep the Root Directory as ./ and the Framework Preset as FastAPI (if prompted).
5. Deploy. No environment variables are required.
6. Open the generated vercel.app URL.

CHECK THE LIVE APP
- /api/health
- /api/materials
- /api/records
- Use the Predictor page to test /api/predict.

The Python runtime trains the included hybrid model from the 303 labelled C17 training records when the function instance starts. First request may take longer while the serverless function initializes. Subsequent requests on a warm instance reuse the loaded model.

LOCAL RUN
Install requirements, then run:
  uvicorn index:app --host 127.0.0.1 --port 8765

Open http://127.0.0.1:8765
