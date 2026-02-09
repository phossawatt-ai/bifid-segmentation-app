import streamlit as st
import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision import transforms
import matplotlib.pyplot as plt
import io

# ==========================================
# 1. ตั้งค่าหน้าเว็บ
# ==========================================
st.set_page_config(page_title="Bifid Segmentation AI", page_icon="🦠")
st.title("🦠 Bifid Bakteria Segmentation")
st.write("อัปโหลดภาพเชื้อแบคทีเรีย เพื่อให้ AI ช่วยวงตำแหน่ง (Segmentation)")

# ==========================================
# 2. โหลดโมเดล (Cache ไว้จะได้ไม่ต้องโหลดใหม่ทุกครั้ง)
# ==========================================
@st.cache_resource
def load_model():
    # สร้างโครงสร้างโมเดล (ต้องเหมือนตอนเทรนเป๊ะๆ)
    model = smp.Unet(encoder_name="resnet18", in_channels=3, classes=2)
    
    # โหลด Weight (map_location='cpu' สำคัญมากสำหรับ Server ฟรีที่ไม่มี GPU)
    model.load_state_dict(torch.load('best_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

# เรียกใช้ฟังก์ชันโหลดโมเดล
try:
    model = load_model()
    st.success("✅ โหลดโมเดลสำเร็จ พร้อมใช้งาน!")
except Exception as e:
    st.error(f"❌ ไม่พบไฟล์โมเดล หรือไฟล์เสียหาย: {e}")
    st.stop()

# ==========================================
# 3. ส่วนอัปโหลดไฟล์
# ==========================================
uploaded_file = st.file_uploader("เลือกไฟล์รูปภาพ (.jpg, .png)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # แสดงปุ่มกดทำนาย
    if st.button("🔍 เริ่มทำนาย (Predict)"):
        with st.spinner('กำลังวิเคราะห์... โปรดรอสักครู่'):
            # --- Preprocess ---
            image = Image.open(uploaded_file).convert("RGB")
            original_size = image.size # เก็บขนาดเดิมไว้ (กว้าง, สูง)
            
            # Resize สำหรับโมเดล (256x256)
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor()
            ])
            input_tensor = transform(image).unsqueeze(0) # เพิ่ม Batch dimension

            # --- Predict ---
            with torch.no_grad():
                output = model(input_tensor)
                pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

            # --- Postprocess (Overlay) ---
            # 1. Resize ภาพจริงให้เหลือ 256x256 เพื่อมาซ้อนทับ
            img_resized = image.resize((256, 256))
            img_np = np.array(img_resized)

            # 2. สร้าง Overlay
            # ใช้ Matplotlib สร้างสี (cmap='spring')
            cmap = plt.get_cmap('spring')
            mask_colored = cmap(pred_mask) # จะได้ค่า RGBA
            
            # ลบสีพื้นหลัง (ค่า 0) ออก ให้โปร่งใส
            mask_colored[..., 3] = np.where(pred_mask == 0, 0, 0.6) # Alpha = 0.6 ถ้าเป็นเชื้อ, 0 ถ้าเป็นbg

            # แปลงกลับเป็นภาพ (0-255)
            mask_overlay = (mask_colored * 255).astype(np.uint8)
            overlay_img = Image.fromarray(mask_overlay)
            
            # รวมภาพจริง + Mask
            final_overlay = Image.blend(img_resized.convert("RGBA"), overlay_img, alpha=0.5).convert("RGB")

            # --- แสดงผล 3 ช่อง ---
            st.write("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.image(img_resized, caption="1. Original", use_container_width=True)
            
            with col2:
                # แสดง Mask ขาวดำ
                st.image(pred_mask * 255, caption="2. Predicted Mask", clamp=True, use_container_width=True)
            
            with col3:
                st.image(final_overlay, caption="3. Overlay Result", use_container_width=True)

            # --- ส่วนดาวน์โหลด ---
            st.write("---")
            # แปลงภาพ Overlay เป็น Bytes เพื่อให้ดาวน์โหลดได้
            buf = io.BytesIO()
            final_overlay.save(buf, format="PNG")
            byte_im = buf.getvalue()

            st.download_button(
                label="⬇️ ดาวน์โหลดภาพผลลัพธ์ (Overlay)",
                data=byte_im,
                file_name="bifid_prediction.png",
                mime="image/png"
            )