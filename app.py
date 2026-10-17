import os
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from datetime import datetime
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import matplotlib
matplotlib.use("Agg")  # مهم عشان الserver يشتغل من غير display
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect
import uuid

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "local-dev-secret-key")
db_url = os.environ.get("DATABASE_URL", "sqlite:///users.db")
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql://", 1)
app.config["SQLALCHEMY_DATABASE_URI"] = db_url
db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"

class Doctor(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)

class AnalysisHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctor.id"), nullable=False)
    predicted_class = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, server_default=db.func.now())
    image_path = db.Column(db.String(200))

@login_manager.user_loader
def load_user(user_id):
    return Doctor.query.get(int(user_id))

with app.app_context():
    db.create_all()
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

# ============ Custom loss/metric functions (زي ما استخدمناهم في التدريب) ============
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dice_coefficient(y_true, y_pred)

def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

# ============ تحميل الموديلات مرة واحدة عند تشغيل السيرفر ============
print("Loading models...")
cnn_model = tf.keras.models.load_model("best_cnn_model.keras")
base_model = cnn_model.get_layer("mobilenetv2_1.00_224")
unet_model = tf.keras.models.load_model(
    "best_unet_model.keras",
    custom_objects={"combined_loss": combined_loss, "dice_coefficient": dice_coefficient}
)
print("Models loaded successfully!")

# ============ Grad-CAM ============
def make_gradcam_heatmap(img_array, model, base_model):
    img_tensor = tf.convert_to_tensor(img_array)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_outputs = base_model(img_tensor, training=False)
        x = model.get_layer("global_average_pooling2d")(conv_outputs)
        x = model.get_layer("dropout")(x, training=False)
        x = model.get_layer("dense")(x)
        x = model.get_layer("dropout_1")(x, training=False)
        predictions = model.get_layer("dense_1")(x)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), pred_index.numpy(), predictions.numpy()[0]

def overlay_gradcam(img, heatmap, alpha=0.35):
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (img.shape[0], img.shape[1])
    ).numpy().squeeze()

    # Remove very weak activations for a cleaner visualization
    heatmap_resized = np.where(
        heatmap_resized < 0.25,
        0,
        heatmap_resized
    )

    max_val = np.max(heatmap_resized)
    if max_val > 0:
        heatmap_resized = heatmap_resized / max_val

    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]

    # Proper transparent overlay
    superimposed = (
        (1 - alpha) * img +
        alpha * jet_heatmap
    )

    superimposed = np.clip(superimposed, 0, 1)
    return superimposed

# ============ Full pipeline ============
def full_pipeline(image_path, output_dir, unique_id):
    results = {}

    # Classification
    cls_img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    cls_array = tf.keras.utils.img_to_array(cls_img) / 255.0
    cls_input = np.expand_dims(cls_array, axis=0)

    heatmap, pred_idx, all_predictions = make_gradcam_heatmap(cls_input, cnn_model, base_model)
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(all_predictions[pred_idx]) * 100

    results["predicted_class"] = predicted_class
    results["confidence"] = round(confidence, 2)
    results["all_probabilities"] = {
        CLASS_NAMES[i]: round(float(all_predictions[i]) * 100, 2) for i in range(len(CLASS_NAMES))
    }

    gradcam_overlay = overlay_gradcam(cls_array, heatmap)
    gradcam_path = os.path.join(output_dir, f"gradcam_{unique_id}.png")
    plt.imsave(gradcam_path, gradcam_overlay)
    results["gradcam_path"] = gradcam_path

    if predicted_class != "no_tumor":
        seg_img = tf.keras.utils.load_img(image_path, target_size=(256, 256), color_mode="grayscale")
        seg_array = tf.keras.utils.img_to_array(seg_img) / 255.0
        seg_input = np.expand_dims(seg_array, axis=0)

        pred_mask = unet_model.predict(seg_input, verbose=0)[0]
        pred_mask_binary = (pred_mask.squeeze() > 0.5).astype(np.float32)

        mask_path = os.path.join(output_dir, f"mask_{unique_id}.png")
        plt.imsave(mask_path, pred_mask_binary, cmap="gray")
        results["mask_path"] = mask_path

        tumor_pixel_count = int(np.sum(pred_mask_binary))
        total_pixels = pred_mask_binary.shape[0] * pred_mask_binary.shape[1]
        results["tumor_area_percentage"] = round((tumor_pixel_count / total_pixels) * 100, 2)
    else:
        results["mask_path"] = None
        results["tumor_area_percentage"] = None

    return results

# ============ Routes ============
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if not username or not password:
            return render_template("signup.html", error="Please fill in all fields")

        existing = Doctor.query.filter_by(username=username).first()
        if existing:
            return render_template("signup.html", error="Username already taken")

        new_doctor = Doctor(username=username, password_hash=generate_password_hash(password))
        db.session.add(new_doctor)
        db.session.commit()
        login_user(new_doctor)
        return redirect("/")

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        doctor = Doctor.query.filter_by(username=username).first()
        if doctor and check_password_hash(doctor.password_hash, password):
            login_user(doctor)
            return redirect("/")
        return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")

@app.route("/history")
@login_required
def history():
    records = AnalysisHistory.query.filter_by(doctor_id=current_user.id).order_by(AnalysisHistory.timestamp.desc()).all()
    return render_template("history.html", records=records)
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/login")
@app.route("/", methods=["GET"])
@login_required
def index():
    return render_template("index.html")

@app.route("/results", methods=["POST"])
@login_required
def results():
    if "mri_image" not in request.files:
        return "No file uploaded", 400

    file = request.files["mri_image"]
    if file.filename == "":
        return "No file selected", 400

    unique_id = str(uuid.uuid4())[:8]
    filename = f"upload_{unique_id}.jpg"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    pipeline_results = full_pipeline(filepath, app.config["UPLOAD_FOLDER"], unique_id)
    new_record = AnalysisHistory(
        doctor_id=current_user.id,
        predicted_class=pipeline_results["predicted_class"],
        confidence=pipeline_results["confidence"],
        image_path=filepath
    )
    db.session.add(new_record)
    db.session.commit()

    return render_template(
        "results.html",
        original_image=filepath,
        gradcam_image=pipeline_results["gradcam_path"],
        mask_image=pipeline_results["mask_path"],
        predicted_class=pipeline_results["predicted_class"],
        confidence=pipeline_results["confidence"],
        all_probabilities=pipeline_results["all_probabilities"],
        tumor_area=pipeline_results["tumor_area_percentage"],unique_id=unique_id
    ) 
@app.route("/download-pdf/<unique_id>")
@login_required
def download_pdf(unique_id):
    original_path = os.path.join(app.config["UPLOAD_FOLDER"], f"upload_{unique_id}.jpg")
    gradcam_path = os.path.join(app.config["UPLOAD_FOLDER"], f"gradcam_{unique_id}.png")
    mask_path = os.path.join(app.config["UPLOAD_FOLDER"], f"mask_{unique_id}.png")
    if not os.path.exists(mask_path):
        mask_path = None

    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], f"report_{unique_id}.pdf")

    cls_img = tf.keras.utils.load_img(original_path, target_size=(224, 224))
    cls_array = tf.keras.utils.img_to_array(cls_img) / 255.0
    cls_input = np.expand_dims(cls_array, axis=0)
    heatmap, pred_idx, all_predictions = make_gradcam_heatmap(cls_input, cnn_model, base_model)
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = round(float(all_predictions[pred_idx]) * 100, 2)
    all_probabilities = {CLASS_NAMES[i]: round(float(all_predictions[i]) * 100, 2) for i in range(len(CLASS_NAMES))}

    tumor_area = None
    if mask_path:
        from PIL import Image as PILImage
        mask_img = PILImage.open(mask_path).convert("L")
        mask_arr = np.array(mask_img)
        tumor_area = round((np.sum(mask_arr > 127) / mask_arr.size) * 100, 2)

    generate_pdf_report(original_path, gradcam_path, mask_path, predicted_class, confidence, all_probabilities, tumor_area, pdf_path)

    from flask import send_file
    return send_file(pdf_path, as_attachment=True, download_name="brain_tumor_report.pdf")

import nibabel as nib

BRATS_FOLDER = "brats_sample"

def calculate_tumor_volume(seg_path):
    seg_img = nib.load(seg_path)
    seg_data = seg_img.get_fdata()
    voxel_dims = tuple(float(d) for d in seg_img.header.get_zooms())
    voxel_volume_mm3 = voxel_dims[0] * voxel_dims[1] * voxel_dims[2]

    wt_voxels = int(np.sum(seg_data > 0))
    tc_voxels = int(np.sum((seg_data == 1) | (seg_data == 4)))
    et_voxels = int(np.sum(seg_data == 4))

    return {
        "wt_volume_cm3": round((wt_voxels * voxel_volume_mm3) / 1000, 2),
        "tc_volume_cm3": round((tc_voxels * voxel_volume_mm3) / 1000, 2),
        "et_volume_cm3": round((et_voxels * voxel_volume_mm3) / 1000, 2),
        "shape": seg_data.shape,
        "voxel_dims": voxel_dims
    }
def generate_pdf_report(original_image, gradcam_image, mask_image, predicted_class, confidence, all_probabilities, tumor_area, output_path):
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Brain Tumor Detection System", styles["Title"]))
    elements.append(Paragraph(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Analysis Images", styles["Heading2"]))
    img_data = [[
        RLImage(original_image, width=5*cm, height=5*cm),
        RLImage(gradcam_image, width=5*cm, height=5*cm),
    ]]
    if mask_image:
        img_data[0].append(RLImage(mask_image, width=5*cm, height=5*cm))
    img_table = Table(img_data)
    elements.append(img_table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Classification Results", styles["Heading2"]))
    elements.append(Paragraph(f"<b>Predicted Class:</b> {predicted_class}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Confidence:</b> {confidence}%", styles["Normal"]))
    elements.append(Spacer(1, 10))

    prob_data = [["Class", "Probability"]] + [[k, f"{v}%"] for k, v in all_probabilities.items()]
    prob_table = Table(prob_data, colWidths=[8*cm, 4*cm])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2980b9")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(prob_table)
    elements.append(Spacer(1, 20))

    if tumor_area:
        elements.append(Paragraph(f"<b>Tumor Area:</b> {tumor_area}% of image", styles["Normal"]))

    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "<i>Disclaimer: This report is generated by an AI-assisted diagnostic tool for research/educational purposes. "
        "It should not replace professional medical diagnosis.</i>",
        styles["Normal"]
    ))

    doc.build(elements)
@app.route("/volume-demo", methods=["GET"])
@login_required
def volume_demo():
    return render_template("volume_demo.html", show_form=True)

@app.route("/volume-demo/analyze", methods=["POST"])
@login_required
def volume_demo_analyze():
    if "flair_file" not in request.files or "seg_file" not in request.files:
        return "Both FLAIR and Segmentation NIfTI files are required", 400

    flair_file = request.files["flair_file"]
    seg_file = request.files["seg_file"]

    if flair_file.filename == "" or seg_file.filename == "":
        return "No file selected", 400

    unique_id = str(uuid.uuid4())[:8]
    flair_path = os.path.join(app.config["UPLOAD_FOLDER"], f"flair_{unique_id}.nii.gz")
    seg_path = os.path.join(app.config["UPLOAD_FOLDER"], f"seg_{unique_id}.nii.gz")
    flair_file.save(flair_path)
    seg_file.save(seg_path)

    flair_img = nib.load(flair_path)
    flair_data = flair_img.get_fdata()
    seg_img = nib.load(seg_path)
    seg_data = seg_img.get_fdata()

    tumor_pixel_counts = [np.sum(seg_data[:, :, i] > 0) for i in range(seg_data.shape[2])]
    best_slice_idx = int(np.argmax(tumor_pixel_counts))

    flair_slice = flair_data[:, :, best_slice_idx]
    seg_slice = seg_data[:, :, best_slice_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(flair_slice.T, cmap="gray", origin="lower")
    axes[0].set_title("FLAIR MRI")
    axes[0].axis("off")
    axes[1].imshow(flair_slice.T, cmap="gray", origin="lower")
    axes[1].imshow(np.ma.masked_where(seg_slice.T == 0, seg_slice.T), cmap="jet", alpha=0.5, origin="lower")
    axes[1].set_title("Tumor Overlay")
    axes[1].axis("off")
    plt.tight_layout()

    volume_image_path = os.path.join(app.config["UPLOAD_FOLDER"], f"volume_{unique_id}.png")
    plt.savefig(volume_image_path)
    plt.close()

    volumes = calculate_tumor_volume(seg_path)

    return render_template(
        "volume_demo.html",
        show_form=False,
        case_id=f"Uploaded Patient Scan ({flair_file.filename})",
        volume_image=volume_image_path,
        wt_volume=volumes["wt_volume_cm3"],
        tc_volume=volumes["tc_volume_cm3"],
        et_volume=volumes["et_volume_cm3"],
        shape=volumes["shape"],
        voxel_dims=volumes["voxel_dims"]
    )
if __name__ == "__main__":
       app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)