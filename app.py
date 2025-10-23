import cv2
import numpy as np
import base64
import io
import json
from flask import Flask, request, jsonify
from PIL import Image
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from flask_cors import CORS
import os
from datetime import datetime

# --- App & DB Initialization ---

app = Flask(__name__)
# Enable CORS to allow the Streamlit frontend to call this backend
CORS(app)

# Configure database. It will use SQLite by default for local runs.
# For production deployment, we'll set the DATABASE_URL environment variable.
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///projects.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- Database Models ---

class User(db.Model):
    """
    User model for storing usernames and hashed passwords.
    """
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    # This 'projects' field links a User to their many Projects
    projects = db.relationship('Project', backref='owner', lazy=True, cascade="all, delete-orphan")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Project(db.Model):
    """
    Stores segmentation projects linked to a user.
    """
    id = db.Column(db.Integer, primary_key=True)
    project_name = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Store settings as a JSON string
    algorithm = db.Column(db.String(50))
    settings_json = db.Column(db.Text) 
    
    # Store images as Base64 text.
    # 'Text' type is used for unlimited length.
    original_image_b64 = db.Column(db.Text, nullable=False)
    segmented_image_b64 = db.Column(db.Text, nullable=False)
    
    # Foreign Key to link to the User table
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)


# --- Authentication Routes ---

@app.route('/register', methods=['POST'])
def register():
    """
    Registers a new user.
    """
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    if not username or not password:
        return jsonify({"success": False, "message": "Username and password are required."}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({"success": False, "message": "Username already exists."}), 400

    new_user = User(username=username)
    new_user.set_password(password)
    db.session.add(new_user)
    db.session.commit()

    return jsonify({"success": True, "message": "User registered successfully."}), 201

@app.route('/login', methods=['POST'])
def login():
    """
    Logs in an existing user.
    """
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    user = User.query.filter_by(username=username).first()

    if user and user.check_password(password):
        # We find the user by ID now, not just name
        return jsonify({"success": True, "message": "Login successful.", "username": user.username}), 200
    else:
        return jsonify({"success": False, "message": "Invalid username or password."}), 401

# --- Image/Project Routes ---

def preprocess_image(file_bytes):
    """
    Loads, decodes, and preprocesses the image as per the report.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_resized = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    flat_img = img_rgb.reshape((-1, 3))
    return img_rgb, flat_img

def encode_image_to_base64(img_array):
    """
    Converts the resulting image array back to a base64 string
    to send to the frontend.
    """
    img_pil = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return img_base64

@app.route('/segment', methods=['POST'])
def segment_image():
    """
    This route now also handles SAVING the project.
    """
    if 'image' not in request.files:
        return jsonify({"success": False, "error": "No image file provided."}), 400

    # --- Read form data ---
    file = request.files['image']
    algo = request.form.get('algorithm', 'kmeans')
    params_str = request.form.get('params', '{}')
    params = json.loads(params_str)
    
    # Data for saving
    should_save = request.form.get('save_project') == 'true'
    project_name = request.form.get('project_name', 'Untitled Project')
    username = request.form.get('username') # Get username from frontend

    # Read and encode original image *before* processing
    file_bytes = file.read()
    # This stores the *raw uploaded file* in the DB
    original_image_b64 = base64.b64encode(file_bytes).decode('utf-8')
    
    # Preprocess the image
    original_img_rgb, flat_img = preprocess_image(file_bytes)

    # --- Apply selected clustering algorithm ---
    try:
        if algo == 'kmeans':
            model = KMeans(n_clusters=params.get('k', 3), random_state=42, n_init=10)
        elif algo == 'dbscan':
            model = DBSCAN(eps=params.get('eps', 10.0), min_samples=params.get('min_samples', 5))
        elif algo == 'gmm':
            model = GaussianMixture(n_components=params.get('n_components', 3), random_state=42)
        else:
            return jsonify({"success": False, "error": "Invalid algorithm."}), 400

        labels = model.fit_predict(flat_img)

        # --- Post-process the result ---
        unique_labels = np.unique(labels)
        colors = np.random.randint(0, 255, size=(len(unique_labels), 3), dtype=np.uint8)
        
        # Handle DBSCAN noise point (-1)
        if -1 in unique_labels:
            label_map = {label: i for i, label in enumerate(unique_labels)}
            mapped_labels = np.array([label_map[l] for l in labels])
            colors[label_map[-1]] = [0, 0, 0] # Set noise to black
            segmented_img_flat = colors[mapped_labels]
        else:
            segmented_img_flat = colors[labels]

        segmented_img = segmented_img_flat.reshape(original_img_rgb.shape)
        
        # Encode *segmented* image to Base64
        segmented_base64 = encode_image_to_base64(segmented_img)
        
        # Encode *resized original* image to Base64 for display
        original_display_b64 = encode_image_to_base64(original_img_rgb)

        # --- NEW: Save to Database if requested ---
        if should_save:
            user = User.query.filter_by(username=username).first()
            if not user:
                return jsonify({"success": False, "error": "User not found for saving."}), 404
            
            new_project = Project(
                project_name=project_name,
                algorithm=algo,
                settings_json=params_str,
                original_image_b64=original_image_b64, # Store the raw original
                segmented_image_b64=segmented_base64,  # Store the new result
                owner=user
            )
            db.session.add(new_project)
            db.session.commit()

        return jsonify({
            "success": True,
            "original_image": original_display_b64, # Resized original
            "segmented_image": segmented_base64
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# --- NEW: Routes to manage saved projects ---

@app.route('/projects/<username>', methods=['GET'])
def get_projects(username):
    """
    Gets a list of all projects for a user.
    """
    user = User.query.filter_by(username=username).first()
    if not user:
        return jsonify({"success": False, "error": "User not found."}), 404
    
    projects_list = []
    # Sort by newest first
    for project in sorted(user.projects, key=lambda p: p.created_at, reverse=True):
        projects_list.append({
            "id": project.id,
            "name": project.project_name,
            "algorithm": project.algorithm,
            "created_at": project.created_at.strftime("%Y-%m-%d %H:%M")
        })
    
    return jsonify({"success": True, "projects": projects_list})

@app.route('/project/<int:project_id>', methods=['GET'])
def get_project(project_id):
    """
    Gets the full data for a single saved project to "load" it.
    """
    project = Project.query.get(project_id)
    if not project:
        return jsonify({"success": False, "error": "Project not found."}), 404
    
    # We must re-process the original image to get the 256x256 display version
    try:
        original_bytes = base64.b64decode(project.original_image_b64)
        original_img_rgb, _ = preprocess_image(original_bytes)
        original_display_b64 = encode_image_to_base64(original_img_rgb)
    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to reload image: {e}"}), 500

    return jsonify({
        "success": True,
        "id": project.id,
        "name": project.project_name,
        "algorithm": project.algorithm,
        "settings": json.loads(project.settings_json),
        "original_image": original_display_b64,
        "segmented_image": project.segmented_image_b64
    })

@app.route('/project/<int:project_id>', methods=['DELETE'])
def delete_project(project_id):
    """
    Deletes a project from the database.
    """
    project = Project.query.get(project_id)
    if not project:
        return jsonify({"success": False, "error": "Project not found."}), 404
    
    db.session.delete(project)
    db.session.commit()
    return jsonify({"success": True, "message": "Project deleted."})


# --- Health Check Route ---
@app.route('/')
def index():
    return "Flask Backend is running."

# --- Main execution ---
# --- Create tables ---
# This code will now run when Render deploys the app
with app.app_context():
    db.create_all()

# --- Main execution (for local only) ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
