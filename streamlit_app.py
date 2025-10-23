import streamlit as st
import requests
from PIL import Image
import io
import base64
import json

# --- Configuration ---
# This is the URL for the backend.
# For local testing, it's http://127.0.0.1:5000
# For deployment, this MUST be changed to your public backend URL.
BACKEND_URL = "https://image-segmentation-1-iadd.onrender.com" 

# --- API Functions ---

def login_user(username, password):
    """
    Calls the Flask backend's /login endpoint.
    """
    try:
        response = requests.post(
            f"{BACKEND_URL}/login", 
            json={"username": username, "password": password}
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"success": False, "message": "Failed to connect to backend. Is it running?"}

def register_user(username, password):
    """
    Calls the Flask backend's /register endpoint.
    """
    try:
        response = requests.post(
            f"{BACKEND_URL}/register", 
            json={"username": username, "password": password}
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"success": False, "message": "Failed to connect to backend."}

def decode_base64_image(base64_string):
    """
    Decodes a base64 string back into a PIL Image for display.
    """
    img_data = base64.b64decode(base64_string)
    return Image.open(io.BytesIO(img_data))

# --- NEW: Project Management Functions ---

def load_user_projects(username):
    """
    Gets the list of saved projects for a user.
    """
    try:
        response = requests.get(f"{BACKEND_URL}/projects/{username}")
        if response.status_code == 200:
            return response.json().get('projects', [])
    except Exception:
        return []
    return []

def load_project_details(project_id):
    """
    Gets the full data (images, settings) for one project.
    """
    try:
        response = requests.get(f"{BACKEND_URL}/project/{project_id}")
        if response.status_code == 200:
            return response.json()
    except Exception:
        return {"success": False, "error": "Failed to load project."}

def delete_project(project_id):
    """
    Deletes a project.
    """
    try:
        response = requests.delete(f"{BACKEND_URL}/project/{project_id}")
        return response.json()
    except Exception:
        return {"success": False, "message": "Failed to delete project."}


# --- Main Application UI ---

def show_segmentation_tool():
    """
    The main segmentation tool UI, now with project saving and loading.
    """
    st.set_page_config(layout="wide")
    st.title("Unsupervised Image Segmentation Tool 🖼️")
    st.caption("Based on the project: Evaluating Cluster Tendency for Optimal Segmentation")

    # --- Session State for Loaded Project ---
    # This dictionary will hold the images and settings of a loaded project
    if "loaded_project" not in st.session_state:
        st.session_state.loaded_project = None

    # --- Sidebar (Configuration) ---
    with st.sidebar:
        st.header(f"Welcome, **{st.session_state.username}**!")
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.loaded_project = None # Clear loaded project on logout
            st.rerun()

        st.divider()
        st.header("New Segmentation")

        # 1. Image Upload
        uploaded_file = st.file_uploader("Upload your image", type=["jpg", "png", "jpeg"])
        
        # 2. Algorithm Selection
        # Map display names to backend keys
        algo_map = {
            "K-Means": "kmeans",
            "DBSCAN": "dbscan",
            "Gaussian Mixture Models (GMM)": "gmm"
        }
        
        # Check if we have a loaded project to set the default algorithm
        current_algo_key = "kmeans"
        if st.session_state.loaded_project:
             current_algo_key = st.session_state.loaded_project.get('algorithm', 'kmeans')
        
        # Find the index of the current algorithm for the selectbox
        current_algo_index = list(algo_map.values()).index(current_algo_key)
        
        algo_display_name = st.selectbox(
            "Select Segmentation Algorithm",
            algo_map.keys(),
            index=current_algo_index
        )
        selected_algo_key = algo_map[algo_display_name]
        
        # 3. Dynamic Parameter Configuration
        st.subheader("Algorithm Parameters")
        params = {}
        # Get settings from loaded project, or use empty dict
        loaded_settings = st.session_state.loaded_project.get('settings', {}) if st.session_state.loaded_project else {}
        
        if selected_algo_key == "kmeans":
            k = st.slider("Number of Clusters (k)", 2, 20, loaded_settings.get('k', 3))
            params = {"k": k}
        
        elif selected_algo_key == "dbscan":
            eps = st.slider("Epsilon (ε)", 1.0, 50.0, loaded_settings.get('eps', 10.0), 0.5)
            min_samples = st.slider("Minimum Samples", 2, 20, loaded_settings.get('min_samples', 5))
            params = {"eps": eps, "min_samples": min_samples}
            
        elif selected_algo_key == "gmm":
            n_components = st.slider("Number of Components", 2, 20, loaded_settings.get('n_components', 3))
            params = {"n_components": n_components}
        
        st.divider()
        
        # 4. NEW: Save Project Options
        st.subheader("Project Options")
        
        # Set default project name from loaded project, or use a default
        default_name = "My New Project"
        if st.session_state.loaded_project:
            default_name = st.session_state.loaded_project.get('name', 'My New Project')
            
        project_name = st.text_input("Project Name", default_name)
        save_project_checkbox = st.checkbox("Save project results", help="Saves the image, settings, and result to your account.")

        # 5. Run Segmentation Button
        run_button = st.button("Run Segmentation", type="primary")

        st.divider()

        # --- NEW: Saved Projects Section ---
        st.header("My Saved Projects")
        
        # Button to clear the currently loaded project/images
        if st.session_state.loaded_project:
            if st.button("Clear Loaded Project"):
                st.session_state.loaded_project = None
                st.rerun()

        projects = load_user_projects(st.session_state.username)
        
        if not projects:
            st.caption("No projects saved yet.")
        else:
            # Display projects in a scrollable container
            with st.container(height=300):
                for p in projects:
                    col1, col2, col3 = st.columns([0.6, 0.2, 0.2])
                    with col1:
                        st.write(f"**{p['name']}**")
                        st.caption(f"{p['algorithm']} | {p['created_at']}")
                    with col2:
                        if st.button("Load", key=f"load_{p['id']}", help="Load this project's settings and results"):
                            result = load_project_details(p['id'])
                            if result and result.get('success'):
                                st.session_state.loaded_project = result # Store full project data
                                st.rerun() # Rerun to update UI
                            else:
                                st.error("Failed to load project.")
                    with col3:
                        if st.button("Del", key=f"del_{p['id']}", type="secondary", help="Delete this project"):
                            delete_project(p['id'])
                            # If we delete the *currently loaded* project, clear it
                            if st.session_state.loaded_project and st.session_state.loaded_project.get('id') == p['id']:
                                st.session_state.loaded_project = None
                            st.rerun() # Rerun to update project list


    # --- Results Display Area ---
    st.header("Results")
    
    col1, col2 = st.columns(2)
    
    if run_button:
        if uploaded_file is None:
            st.error("Please upload an image first.")
        else:
            with st.spinner("Processing image... This may take a moment."):
                files = {'image': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                # Pass all data to the backend
                form_data = {
                    "algorithm": selected_algo_key,
                    "params": json.dumps(params),
                    "save_project": save_project_checkbox,
                    "project_name": project_name,
                    "username": st.session_state.username # Send username
                }
                
                try:
                    response = requests.post(f"{BACKEND_URL}/segment", files=files, data=form_data)
                    
                    if response.status_code == 200:
                        data = response.json()
                        if data.get("success"):
                            # Store the new result in the session state to display it
                            st.session_state.loaded_project = {
                                "name": project_name,
                                "algorithm": selected_algo_key,
                                "settings": params,
                                "original_image": data['original_image'],
                                "segmented_image": data['segmented_image']
                            }
                            st.rerun() # Rerun to display the new images
                        else:
                            st.error(f"Error from backend: {data.get('error', 'Unknown')}")
                    else:
                        st.error(f"Backend error: {response.status_code}")
                        st.json(response.json())
                
                except requests.exceptions.ConnectionError:
                    st.error(f"Connection Error: Could not connect to backend at {BACKEND_URL}.")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")

    # If no button was pressed, check if we have a project loaded in session state
    elif st.session_state.loaded_project:
        with col1:
            st.image(decode_base64_image(st.session_state.loaded_project['original_image']), caption="Original Image")
        with col2:
            st.image(decode_base64_image(st.session_state.loaded_project['segmented_image']), caption="Segmented Result")
    else:
        # Default state
        st.info("Upload an image or load a saved project to see results.")


def show_login_page():
    """
    Displays the login and registration forms.
    """
    st.set_page_config(layout="centered")
    st.title("Project Login")

    with st.container(border=True):
        tab1, tab2 = st.tabs(["Login", "Register"])

        # --- Login Tab ---
        with tab1:
            with st.form("login_form"):
                login_username = st.text_input("Username", key="login_user")
                login_password = st.text_input("Password", type="password", key="login_pass")
                login_button = st.form_submit_button("Login")

                if login_button:
                    if not login_username or not login_password:
                        st.error("Please enter both username and password.")
                    else:
                        result = login_user(login_username, login_password)
                        if result.get("success"):
                            st.session_state.logged_in = True
                            st.session_state.username = result.get('username') # Get username from backend
                            st.rerun()
                        else:
                            st.error(f"Login failed: {result.get('message')}")

        # --- Register Tab ---
        with tab2:
            with st.form("register_form"):
                reg_username = st.text_input("Username", key="reg_user")
                reg_password = st.text_input("Password", type="password", key="reg_pass")
                reg_password_confirm = st.text_input("Confirm Password", type="password", key="reg_pass_conf")
                register_button = st.form_submit_button("Register")

                if register_button:
                    if not reg_username or not reg_password:
                        st.error("Please enter both username and password.")
                    elif reg_password != reg_password_confirm:
                        st.error("Passwords do not match.")
                    else:
                        result = register_user(reg_username, reg_password)
                        if result.get("success"):
                            st.success(f"Registration successful! Please login.")
                        else:
                            st.error(f"Registration failed: {result.get('message')}")

# --- Main App Logic (Session State) ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

if st.session_state.logged_in:
    show_segmentation_tool()
else:

    show_login_page()
