from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import pandas as pd

app = Flask(__name__)

DATASET = "dataset"
ATT_FILE = "attendance/attendance.xlsx"
NUM_IMAGES = 6 

def check_image_quality(img):
    """Check if image meets quality standards"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Check brightness
    brightness = np.mean(gray)
    if brightness < 40:
        return False, "Too dark. Please increase lighting."
    if brightness > 230:
        return False, "Too bright. Please reduce lighting."
    
    # Check blur
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 80:
        return False, "Image is blurry. Please hold steady."
    
    # Check face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))
    
    if len(faces) == 0:
        return False, "No face detected. Please face the camera."
    if len(faces) > 1:
        return False, "Multiple faces detected. Please ensure only your face is visible."
    
    return True, "OK"

def augment_image(img):
    """Create augmented versions of the image"""
    augmented = []
    
    # Original
    augmented.append(("original", img.copy()))
    
    # Brightness variations
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    augmented.append(("bright", bright))
    
    dim = cv2.convertScaleAbs(img, alpha=0.8, beta=-20)
    augmented.append(("dim", dim))
    
    # Horizontal flip
    flipped = cv2.flip(img, 1)
    augmented.append(("flipped", flipped))
    
    # Slight rotation left
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, 5, 1.0)
    rotated_left = cv2.warpAffine(img, M, (w, h))
    augmented.append(("rot_left", rotated_left))
    
    # Slight rotation right
    M = cv2.getRotationMatrix2D(center, -5, 1.0)
    rotated_right = cv2.warpAffine(img, M, (w, h))
    augmented.append(("rot_right", rotated_right))
    
    return augmented

@app.route("/")
def home():
    return render_template("register.html")

@app.route("/register", methods=["POST"])
def register():
    reg_no = request.form["reg_no"].strip().upper()
    email = request.form.get("email", "").strip()
    phone = request.form.get("phone", "").strip()

    # Validate input
    if not reg_no:
        return """
        <script>
            alert("Error: USN/Register Number is required!");
            window.location.href="/";
        </script>
        """
    
    if not email:
        return """
        <script>
            alert("Error: Email is required!");
            window.location.href="/";
        </script>
        """
    
    if not phone:
        return """
        <script>
            alert("Error: Phone number is required!");
            window.location.href="/";
        </script>
        """

    user_path = os.path.join(DATASET, reg_no)

    os.makedirs(DATASET, exist_ok=True)

    # Check if user already exists
    is_existing_user = os.path.exists(user_path)
    
    if is_existing_user:
        # User exists - show error message
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Registration Error</title>
            <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
            <style>
                * {{
                    box-sizing: border-box;
                    margin: 0;
                    padding: 0;
                    font-family: 'Inter', system-ui, sans-serif;
                }}
                body {{
                    min-height: 100vh;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 20px;
                }}
                .card {{
                    background: white;
                    border-radius: 24px;
                    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
                    padding: 40px;
                    text-align: center;
                    max-width: 400px;
                    width: 100%;
                    position: relative;
                    overflow: hidden;
                }}
                .card::before {{
                    content: "";
                    position: absolute;
                    top: 0;
                    left: 0;
                    right: 0;
                    height: 4px;
                    background: linear-gradient(90deg, #e74c3c, #c0392b);
                }}
                .icon {{
                    width: 80px;
                    height: 80px;
                    background: #fee2e2;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    margin: 0 auto 20px;
                    font-size: 40px;
                }}
                h1 {{
                    font-size: 1.5rem;
                    font-weight: 700;
                    color: #1a202c;
                    margin-bottom: 12px;
                }}
                .message {{
                    font-size: 1rem;
                    color: #718096;
                    margin-bottom: 24px;
                    line-height: 1.5;
                }}
                .usn {{
                    background: #f7fafc;
                    padding: 8px 16px;
                    border-radius: 8px;
                    font-weight: 600;
                    color: #e53e3e;
                    display: inline-block;
                    margin: 8px 0;
                }}
                .btn {{
                    display: inline-flex;
                    align-items: center;
                    justify-content: center;
                    gap: 8px;
                    background: linear-gradient(135deg, #667eea, #764ba2);
                    color: white;
                    padding: 14px 28px;
                    border-radius: 12px;
                    text-decoration: none;
                    font-weight: 600;
                    font-size: 1rem;
                    border: none;
                    cursor: pointer;
                    transition: transform 0.2s, box-shadow 0.2s;
                }}
                .btn:hover {{
                    transform: translateY(-2px);
                    box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
                }}
            </style>
        </head>
        <body>
            <div class="card">
                <div class="icon">⚠️</div>
                <h1>Already Registered!</h1>
                <div class="message">
                    The USN <span class="usn">{reg_no}</span> is already registered in the system.
                    <br><br>
                    Please contact the administrator if you need to update your information.
                </div>
                <a href="/" class="btn">← Go Back to Registration</a>
            </div>
        </body>
        </html>
        """
    if not is_existing_user:
        os.makedirs(user_path)

    # Try to get uploaded photos
    uploaded_files = request.files.getlist("photos")
    uploaded_files = [f for f in uploaded_files if f and f.filename]

    saved_count = 0
    if not is_existing_user and len(uploaded_files) > 0:
        # If user uploaded 6 photos, save them all without quality checks
        if len(uploaded_files) >= NUM_IMAGES:
            for idx, file in enumerate(uploaded_files[:NUM_IMAGES], start=1):
                try:
                    filename = secure_filename(file.filename)
                    save_path = os.path.join(user_path, f"img{idx}.jpg")
                    file.save(save_path)
                    saved_count += 1
                except Exception as e:
                    print(f"Error saving image {idx}: {e}")
                    continue
            print(f"Saved {saved_count} uploaded images")
        else:
            # Less than 6 photos uploaded - save with quality checks
            for idx, file in enumerate(uploaded_files[:NUM_IMAGES], start=1):
                try:
                    filename = secure_filename(file.filename)
                    save_path = os.path.join(user_path, f"img{idx}.jpg")
                    file.save(save_path)
                    
                    # Verify image quality
                    img = cv2.imread(save_path)
                    is_good, msg = check_image_quality(img)
                    if not is_good:
                        os.remove(save_path)
                        print(f"Image {idx} rejected: {msg}")
                        continue
                    
                    saved_count += 1
                except Exception as e:
                    print(f"Error saving image {idx}: {e}")
                    continue
            print(f"Saved {saved_count} high-quality uploaded images")
    
    # Capture remaining images from camera if needed
    if not is_existing_user and saved_count < NUM_IMAGES:
        remaining = NUM_IMAGES - saved_count
        if saved_count > 0:
            print(f"Need {remaining} more images from camera")
        else:
            print(f"Capture {NUM_IMAGES} images from camera")
        cam = cv2.VideoCapture(0)
        count = saved_count + 1
        
        print(f"\n=== CAMERA CAPTURE MODE ===")
        print(f"Capture {remaining} more images by pressing 'C' for each")
        print(f"Press 'Q' to cancel\n")
        
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while count <= NUM_IMAGES:
                ret, frame = cam.read()
                if not ret:
                    print("Camera error, retrying...")
                    cv2.waitKey(100)
                    continue
                
                # Check quality before saving
                is_good, msg = check_image_quality(frame)
                
                # Display frame with instructions
                display_frame = frame.copy()
                status_color = (0, 255, 0) if is_good else (0, 0, 255)
                
                # Progress bar at top
                progress = int((count - 1) / NUM_IMAGES * 300)
                cv2.rectangle(display_frame, (10, 10), (310, 35), (50, 50, 50), -1)
                cv2.rectangle(display_frame, (10, 10), (10 + progress, 35), (0, 255, 0), -1)
                cv2.putText(display_frame, f"Progress: {count-1}/{NUM_IMAGES}", (15, 28),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Status message
                cv2.putText(display_frame, f"Image {count}/{NUM_IMAGES}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(display_frame, msg, (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                # Instructions
                if is_good:
                    cv2.putText(display_frame, "Press 'C' to capture this image", (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(display_frame, "Adjust position/lighting", (10, 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                cv2.putText(display_frame, "Press 'Q' to quit", (10, 180),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                cv2.imshow("Registration - Press C to Capture", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('c'):
                    if is_good:
                        # Save high-quality image
                        save_path = os.path.join(user_path, f"img{count}.jpg")
                        cv2.imwrite(save_path, frame)
                        print(f"  ✓ Saved image {count}/{NUM_IMAGES}")
                        count += 1
                        
                        # Show success feedback
                        success_frame = frame.copy()
                        cv2.putText(success_frame, "SAVED!", (200, 240),
                                   cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                        cv2.imshow("Registration - Press C to Capture", success_frame)
                        cv2.waitKey(800)  # Show success for 800ms
                    else:
                        print(f"  ✗ Image rejected: {msg}")
                        
                elif key == ord('q'):
                    print("  Capture cancelled by user")
                    break
            
        cam.release()
        cv2.destroyAllWindows()
        
        saved_images = count - 1
        print(f"\nCapture complete: {saved_images}/{NUM_IMAGES} images saved")
        
        if saved_images < NUM_IMAGES:
            print(f"WARNING: Only {saved_images} images captured. Registration may have lower accuracy.")

    # -----------------------
    # Update Excel with USN, email, phone
    # -----------------------
    os.makedirs("attendance", exist_ok=True)

    if os.path.exists(ATT_FILE):
        df = pd.read_excel(ATT_FILE)
    else:
        df = pd.DataFrame(columns=["Reg_No", "Gmail", "Phone"])

    # Ensure required columns exist
    for col in ["Reg_No", "Gmail", "Phone"]:
        if col not in df.columns:
            if col == "Reg_No":
                df[col] = ""
            else:
                df[col] = ""

    if reg_no in df["Reg_No"].values:
        # Update existing row
        df.loc[df["Reg_No"] == reg_no, "Gmail"] = email
        df.loc[df["Reg_No"] == reg_no, "Phone"] = phone
    else:
        # New student row, keep all existing date columns with "Absent"
        row = {"Reg_No": reg_no, "Gmail": email, "Phone": phone}
        for col in df.columns:
            if col not in row:
                # Treat any extra columns (dates) as attendance entries
                row[col] = "Absent"
        df.loc[len(df)] = row

    df.to_excel(ATT_FILE, index=False)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Registration Successful</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                font-family: 'Inter', system-ui, sans-serif;
            }}
            body {{
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 20px;
            }}
            .card {{
                background: white;
                border-radius: 24px;
                box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
                padding: 40px;
                text-align: center;
                max-width: 400px;
                width: 100%;
                position: relative;
                overflow: hidden;
            }}
            .card::before {{
                content: "";
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 4px;
                background: linear-gradient(90deg, #48bb78, #38a169);
            }}
            .icon {{
                width: 80px;
                height: 80px;
                background: #c6f6d5;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                margin: 0 auto 20px;
                font-size: 40px;
                animation: scaleIn 0.5s ease-out;
            }}
            @keyframes scaleIn {{
                0% {{ transform: scale(0); }}
                50% {{ transform: scale(1.2); }}
                100% {{ transform: scale(1); }}
            }}
            h1 {{
                font-size: 1.5rem;
                font-weight: 700;
                color: #1a202c;
                margin-bottom: 12px;
            }}
            .message {{
                font-size: 1rem;
                color: #718096;
                margin-bottom: 24px;
                line-height: 1.5;
            }}
            .usn {{
                background: #f0fff4;
                padding: 8px 16px;
                border-radius: 8px;
                font-weight: 600;
                color: #38a169;
                display: inline-block;
                margin: 8px 0;
            }}
            .details {{
                background: #f7fafc;
                border-radius: 12px;
                padding: 16px;
                margin-bottom: 24px;
                text-align: left;
            }}
            .detail-row {{
                display: flex;
                justify-content: space-between;
                padding: 8px 0;
                border-bottom: 1px solid #e2e8f0;
            }}
            .detail-row:last-child {{
                border-bottom: none;
            }}
            .detail-label {{
                color: #718096;
                font-size: 0.875rem;
            }}
            .detail-value {{
                color: #1a202c;
                font-weight: 500;
                font-size: 0.875rem;
            }}
            .btn {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
                background: linear-gradient(135deg, #48bb78, #38a169);
                color: white;
                padding: 14px 28px;
                border-radius: 12px;
                text-decoration: none;
                font-weight: 600;
                font-size: 1rem;
                border: none;
                cursor: pointer;
                transition: transform 0.2s, box-shadow 0.2s;
            }}
            .btn:hover {{
                transform: translateY(-2px);
                box-shadow: 0 10px 20px rgba(72, 187, 120, 0.3);
            }}
            .confetti {{
                position: absolute;
                width: 10px;
                height: 10px;
                background: #f56565;
                animation: confetti-fall 3s ease-out forwards;
            }}
            @keyframes confetti-fall {{
                0% {{ transform: translateY(-100px) rotate(0deg); opacity: 1; }}
                100% {{ transform: translateY(400px) rotate(720deg); opacity: 0; }}
            }}
        </style>
    </head>
    <body>
        <div class="card">
            <div class="icon">✅</div>
            <h1>Registration Successful!</h1>
            <div class="message">
                Welcome! Your face has been registered successfully.
            </div>
            <div class="details">
                <div class="detail-row">
                    <span class="detail-label">USN/Reg No:</span>
                    <span class="detail-value">{reg_no}</span>
                </div>
                <div class="detail-row">
                    <span class="detail-label">Email:</span>
                    <span class="detail-value">{email}</span>
                </div>
                <div class="detail-row">
                    <span class="detail-label">Phone:</span>
                    <span class="detail-value">{phone}</span>
                </div>
            </div>
            <a href="/" class="btn">← Register Another Student</a>
        </div>
        <script>
            // Add confetti effect
            for (let i = 0; i < 20; i++) {{
                setTimeout(() => {{
                    const confetti = document.createElement('div');
                    confetti.className = 'confetti';
                    confetti.style.left = Math.random() * 100 + '%';
                    confetti.style.backgroundColor = ['#f56565', '#48bb78', '#4299e1', '#ed8936', '#9f7aea'][Math.floor(Math.random() * 5)];
                    confetti.style.animationDelay = Math.random() * 2 + 's';
                    document.body.appendChild(confetti);
                    setTimeout(() => confetti.remove(), 3000);
                }}, i * 100);
            }}
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    app.run(port=5000, debug=True)
