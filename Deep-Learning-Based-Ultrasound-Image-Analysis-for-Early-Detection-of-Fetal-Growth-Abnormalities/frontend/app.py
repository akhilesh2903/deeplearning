import sys
import os
from flask import Flask, render_template, send_from_directory, jsonify

# Force UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/uploads/<path:filename>')
def serve_uploads(filename):
    """Serve uploaded and generated visualization images directly when accessed on port 3000."""
    backend_uploads = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend', 'uploads'))
    if os.path.exists(os.path.join(backend_uploads, filename)):
        return send_from_directory(backend_uploads, filename)
    root_uploads = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'uploads'))
    if os.path.exists(os.path.join(root_uploads, filename)):
        return send_from_directory(root_uploads, filename)
    return jsonify({'error': f'File {filename} not found'}), 404

if __name__ == '__main__':
    print("================================================================================")
    print(" FRONTEND SERVER STARTED")
    print("================================================================================")
    print(" Open browser at: http://localhost:3000")
    print(" Ensure backend is running separately on port 5000!")
    print("================================================================================")
    app.run(port=3000, debug=True)
