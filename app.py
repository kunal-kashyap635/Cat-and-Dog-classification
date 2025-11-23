# Import necessary libraries
from flask import Flask, render_template, request, redirect, url_for, flash
import os
# Set environment variable to disable OneDNN optimizations (may be needed for some TensorFlow versions)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from werkzeug.utils import secure_filename  # For secure file uploads
from PIL import Image  # Python Imaging Library for image processing
import numpy as np  # Numerical computing library
from keras import models  # Keras for loading our trained model

# Initialize the Flask application
app = Flask(__name__)

# Set a secret key for Flask's session management (needed for flash messages)
# Note: In production, use a proper secret key, not 'dev'
app.secret_key = 'dev'

# Configure upload settings:
UPLOAD_FOLDER = 'static/uploads'  # Folder where uploaded images will be stored
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # Set maximum upload size to 16MB to prevent large file uploads

# Define which file extensions are allowed for upload
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Load the pre-trained machine learning model
# This model was trained to classify cats and dogs
model = models.load_model('./catanddogclassification.h5')

# Helper function to check if a filename has an allowed extension
def allowed_file(filename):
    # Check if the filename has an extension and if it's in our allowed set
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Define the home page route - this is what users see first
@app.route('/')
def home():
    # Render the home.html template (located in the templates folder)
    return render_template('home.html')

# Define the prediction route that handles file uploads
@app.route('/predict', methods=['POST'])
def predict():
    # First check if the request contains a file
    if 'file' not in request.files:
        # If no file, redirect back to home page
        return redirect(url_for('home'))
    
    # Get the uploaded file from the request
    file = request.files['file']
    
    # Check if user submitted an empty file
    if file.filename == '':
        return redirect(url_for('home'))
    
    # If file exists and has allowed extension
    if file and allowed_file(file.filename):
        # Make the filename safe (remove special characters, etc.)
        filename = secure_filename(file.filename)
        # Create full path to save the file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        # Save the file to our upload folder
        file.save(filepath)
        
        try:
            # Open the image and resize to 256x256 pixels (model expects this size)
            img = Image.open(filepath).resize((256, 256))

            # Convert image to numpy array and normalize pixel values to 0-1 range
            img_array = np.array(img) / 255.0

            # Add an extra dimension (batch dimension) because model expects batches
            img_array = np.expand_dims(img_array, axis=0)
            
            # Make prediction using our loaded model
            prediction = model.predict(img_array)
            
            # Interpret the prediction:
            # Model outputs a value between 0 and 1
            # > 0.5 we consider it a dog, <= 0.5 a cat
            if prediction[0][0] > 0.5:
                label = "dog"
                confidence = float(prediction[0][0])  # Raw confidence score
            else:
                label = "cat"
                confidence = 1 - float(prediction[0][0])  # For cat, we take 1-prediction
            
            # Convert confidence to percentage for display (0-100%)
            # Ensure confidence is between 0.5 and 1.0 (since we're showing confidence for the predicted class)
            confidence = max(confidence, 1 - confidence)  # Always show confidence for the predicted class
            confidence_percent = round(confidence * 100, 2)  # Convert to percentage and round to 2 decimal places)
            
            # Render the result template with our prediction information
            return render_template('result.html', 
                                 filename=filename,  # Original filename
                                 label=label,  # "cat" or "dog"
                                 confidence=confidence,  # Raw confidence (0-1)
                                 confidence_percent=confidence_percent)  # Percentage (0-100)
        
        # If something goes wrong during image processing
        except Exception as e:
            # Show error message to user
            flash('Error processing image')
            # Log the error for debugging
            app.logger.error(f"Error processing image: {str(e)}")
            return redirect(url_for('home'))
    
    # If file type is not allowed
    else:
        flash('Allowed file types are: png, jpg, jpeg, gif')
        return redirect(url_for('home'))

# This runs when we start the script directly (not when imported)
if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    # Start the Flask development server
    # Runs on port 3000 with debug mode enabled (shows detailed errors)
    app.run(port=3000, debug=True)