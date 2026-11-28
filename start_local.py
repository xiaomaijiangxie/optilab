from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / '.env')
from server import app
app.run(host='127.0.0.1', port=5000, debug=False, threaded=True, use_reloader=False)
