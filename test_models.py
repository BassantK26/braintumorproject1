import tensorflow as tf
import tensorflow.keras.backend as K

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

print("Loading CNN model...")
cnn_model = tf.keras.models.load_model("best_cnn_model.keras")
print("CNN model loaded successfully!")
print("CNN input shape:", cnn_model.input_shape)
print("CNN output shape:", cnn_model.output_shape)

print("\nLoading U-Net model...")
best_unet = tf.keras.models.load_model(
    "best_unet_model.keras",
    custom_objects={"combined_loss": combined_loss, "dice_coefficient": dice_coefficient}
)
print("U-Net model loaded successfully!")
print("U-Net input shape:", best_unet.input_shape)
print("U-Net output shape:", best_unet.output_shape)

print("\n✅ Both models loaded successfully on this machine!")