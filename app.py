import os
import uuid
import cv2
from flask import Flask, request, render_template, send_from_directory, jsonify
from enhance import enhance_jewelry_image

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/enhance', methods=['POST'])
def enhance():
    if 'image' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    s_thresh = int(request.form.get('s_thresh', 14))
    upscale_factor = int(request.form.get('upscale_factor', 1))
    upscale_method = request.form.get('upscale_method', 'lanczos')
    
    print(f"DEBUG - Received enhancement request form: {dict(request.form)}")
    
    # Parse boolean flags
    remove_dust = request.form.get('remove_dust', 'true').lower() == 'true'
    robust_crop = request.form.get('robust_crop', 'true').lower() == 'true'
    fill_holes = request.form.get('fill_holes', 'true').lower() == 'true'
    
    # Parse back view coordinates (percentages)
    back_view_x = request.form.get('back_view_x')
    back_view_y = request.form.get('back_view_y')
    back_view_w = request.form.get('back_view_w')
    back_view_h = request.form.get('back_view_h')
    
    back_view_coords = None
    if back_view_x is not None and back_view_y is not None and back_view_w is not None and back_view_h is not None:
        try:
            back_view_coords = (
                float(back_view_x),
                float(back_view_y),
                float(back_view_w),
                float(back_view_h)
            )
        except ValueError:
            pass
    
    # Save uploaded file
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1]
    input_filename = f"{file_id}_input{ext}"
    output_filename = f"{file_id}_output{ext}"
    
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
    
    file.save(input_path)
    
    try:
        # Run enhancement pipeline
        enhance_jewelry_image(
            input_path, 
            output_path, 
            s_thresh=s_thresh, 
            upscale_factor=upscale_factor, 
            upscale_method=upscale_method,
            remove_dust=remove_dust,
            robust_crop=robust_crop,
            fill_holes=fill_holes,
            back_view_coords=back_view_coords
        )
        return jsonify({
            'input_url': f'/uploads/{input_filename}',
            'output_url': f'/uploads/{output_filename}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
