#!/usr/bin/env python3
"""
Jewelry Image Enhancer
A high-performance, cost-effective tool using full-resolution LAB contrast,
floating-point dual-scale sharpening, and dynamic test controls for dust, crop, and hole filling.
"""

import os
import argparse
import cv2
import numpy as np

def enhance_jewelry_image(image_path, output_path=None, s_thresh=14, morph_kernel_size=5, 
                          upscale_factor=1, upscale_method="lanczos",
                          remove_dust=True, robust_crop=True, fill_holes=True,
                          back_view_coords=None, crop_image=True):
    # 1. Load original image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at path: {image_path}")
    
    h, w = img.shape[:2]

    # Crop and enhance back view if coordinates are supplied
    back_view_img = None
    if back_view_coords is not None:
        bx_pct, by_pct, bw_pct, bh_pct = back_view_coords
        
        # Convert percentages to actual pixel values
        bx = int(bx_pct * w / 100.0)
        by = int(by_pct * h / 100.0)
        bw = int(bw_pct * w / 100.0)
        bh = int(bh_pct * h / 100.0)
        
        # Ensure within bounds
        bx = max(0, min(bx, w - 1))
        by = max(0, min(by, h - 1))
        bw = max(10, min(bw, w - bx))
        bh = max(10, min(bh, h - by))
        
        # Crop raw back view
        raw_back_view = img[by:by+bh, bx:bx+bw]
        
        # Save to temporary path and process using this enhancer recursively (no double crop, 2x zoom)
        temp_input_path = image_path.replace("_input", "_back_view_raw")
        temp_output_path = image_path.replace("_input", "_back_view_enhanced")
        cv2.imwrite(temp_input_path, raw_back_view)
        
        try:
            enhance_jewelry_image(
                temp_input_path,
                temp_output_path,
                s_thresh=s_thresh,
                upscale_factor=2,
                upscale_method="lanczos",
                remove_dust=False,
                robust_crop=False,
                fill_holes=fill_holes,
                back_view_coords=None,
                crop_image=False
            )
            back_view_img = cv2.imread(temp_output_path)
            
            # Clean up temporary files
            if os.path.exists(temp_input_path):
                os.remove(temp_input_path)
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
        except Exception as ex:
            print(f"Error enhancing back view: {ex}")
    
    # 2. Segment jewelry for old-style crop fallback
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_gold = np.array([5, s_thresh, 40])
    upper_gold = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower_gold, upper_gold)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Crop borders: Way 2 (Robust Crop) vs Old crop
    if crop_image:
        if robust_crop:
            print("Using Way 2: Robust Luminance Crop...")
            lab_orig = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_orig, _, _ = cv2.split(lab_orig)
            _, card_mask = cv2.threshold(l_orig, 160, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(card_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                x_min, y_min, w_c, h_c = cv2.boundingRect(largest_contour)
                margin = 25
                y_min = max(0, y_min + margin)
                y_max = min(h, y_min + h_c - margin)
                x_min = max(0, x_min + margin)
                x_max = min(w, x_min + w_c - margin)
                cropped_img = img[y_min:y_max, x_min:x_max]
            else:
                cropped_img = img
        else:
            print("Using Old Saturation-Based Crop...")
            coords = np.argwhere(mask_cleaned > 0)
            if len(coords) == 0:
                cropped_img = img
            else:
                y_min, x_min = coords.min(axis=0)
                y_max, x_max = coords.max(axis=0)
                margin_y = int((y_max - y_min) * 0.08)
                margin_x = int((x_max - x_min) * 0.08)
                y_min = max(0, y_min - margin_y)
                y_max = min(h, y_max + margin_y)
                x_min = max(0, x_min - margin_x)
                x_max = min(w, x_min + margin_x)
                cropped_img = img[y_min:y_max, x_min:x_max]
    else:
        print("Skipping cropping for back-view sub-image...")
        cropped_img = img

    # 3. Handle Upscaling (1x, 2x, or 4x)
    if upscale_factor > 1:
        if upscale_method == "fsrcnn" and upscale_factor == 2:
            max_ai_width = 1200
            h_c, w_c = cropped_img.shape[:2]
            if w_c > max_ai_width:
                scale = max_ai_width / w_c
                cropped_resized = cv2.resize(cropped_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            else:
                cropped_resized = cropped_img

            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "fsrcnn_x2.pb")
            if not os.path.exists(model_path):
                model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "FSRCNN_x2.pb")

            if os.path.exists(model_path):
                print(f"Upscaling 2x using local AI Model (FSRCNN) from shape {cropped_resized.shape}...")
                sr = cv2.dnn_superres.DnnSuperResImpl_create()
                sr.readModel(model_path)
                sr.setModel("fsrcnn", 2)
                upscaled = sr.upsample(cropped_resized)
            else:
                print("Warning: FSRCNN_x2.pb not found. Falling back to Lanczos4 upscaling.")
                upscaled = cv2.resize(cropped_img, (None, None), fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)

        elif upscale_method == "edsr" and upscale_factor == 4:
            print("Upscaling 4x using Bicubic interpolation...")
            upscaled = cv2.resize(cropped_img, (None, None), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        else:
            print(f"Upscaling {upscale_factor}x using Lanczos4 interpolation...")
            upscaled = cv2.resize(cropped_img, (None, None), fx=upscale_factor, fy=upscale_factor, interpolation=cv2.INTER_LANCZOS4)
    else:
        upscaled = cropped_img

    # 4. Create dilated mask around the jewelry using luminance segmentation (on cropped_img 1x)
    # Convert cropped_img to LAB and HSV
    lab_c = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2LAB)
    l_c, a_c, b_c = cv2.split(lab_c)
    hsv_c = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)
    
    # Find background Otsu threshold to adaptively detect white/light-gray card
    otsu_val, _ = cv2.threshold(l_c, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    l_thresh = int(otsu_val - 12)
    l_thresh = np.clip(l_thresh, 160, 190)
    
    # Detect all pixels darker than the background (jewelry + shadows)
    _, dark_mask = cv2.threshold(l_c, l_thresh, 255, cv2.THRESH_BINARY_INV)
    
    # Also include high-saturation gold just in case
    lower_gold = np.array([5, s_thresh, 40])
    upper_gold = np.array([40, 255, 255])
    gold_mask = cv2.inRange(hsv_c, lower_gold, upper_gold)
    
    combined_mask = cv2.bitwise_or(dark_mask, gold_mask)
    
    # Bridge chain segments using MORPH_CLOSE if fill_holes is enabled
    if fill_holes:
        print("Using Way 3: Merging jewelry segments and sealing holes...")
        close_size = 35
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, close_kernel)
    else:
        closed_mask = combined_mask
        
    # Filter out small isolated noise (dust spots) & border-touching table lines
    if remove_dust:
        print("Using Way 1: Filtering dust spots & border lines...")
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
        clean_mask = np.zeros_like(combined_mask)
        
        min_area = 1500
        h_c_dim, w_c_dim = cropped_img.shape[:2]
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x_box = stats[i, cv2.CC_STAT_LEFT]
            y_box = stats[i, cv2.CC_STAT_TOP]
            w_box = stats[i, cv2.CC_STAT_WIDTH]
            h_box = stats[i, cv2.CC_STAT_HEIGHT]
            
            # Discard components touching the very borders of the image
            margin_border = 3
            touches_border = (x_box <= margin_border or y_box <= margin_border or 
                              (x_box + w_box) >= (w_c_dim - margin_border) or 
                              (y_box + h_box) >= (h_c_dim - margin_border))
            
            if area > min_area and not touches_border:
                clean_mask[labels == i] = 255
    else:
        clean_mask = closed_mask

    # Dilate mask to cover the jewelry edges and soft shadows
    dilation_size = 35
    dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
    dilated_mask = cv2.dilate(clean_mask, dilation_kernel)
    
    # Blur dilated mask to create a soft transition to white
    blur_size = 25
    feather_mask_1x = cv2.GaussianBlur(dilated_mask.astype(float) / 255.0, (blur_size, blur_size), 0)
    
    # Now upscale the feather_mask_1x to match upscaled dimensions
    h_u, w_u = upscaled.shape[:2]
    feather_mask = cv2.resize(feather_mask_1x, (w_u, h_u), interpolation=cv2.INTER_LINEAR)
    feather_mask = np.expand_dims(feather_mask, axis=-1)

    # 5. Convert to LAB color space to enhance details and preserve gold color
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 6. Smoothly map highlights in the L channel to whiten the background card
    white_point = 185
    black_point = 100
    L_mapped = l.copy()
    
    mask_mid = (l >= black_point) & (l <= white_point)
    L_mapped[mask_mid] = black_point + (l[mask_mid] - black_point) * (255.0 - black_point) / (white_point - black_point)
    L_mapped[l > white_point] = 255

    # 7. Apply CLAHE to enhance contrast of the jewelry details
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(L_mapped)

    # 8. Apply Dual-Scale Unsharp Masking in floating-point space to prevent sequential clipping
    blurred_fine = cv2.GaussianBlur(l_clahe, (5, 5), 1.5)
    blurred_edge = cv2.GaussianBlur(l_clahe, (15, 15), 3.0)
    
    l_clahe_f = l_clahe.astype(float)
    detail_fine = l_clahe_f - blurred_fine.astype(float)
    detail_edge = l_clahe_f - blurred_edge.astype(float)
    
    l_sharp_f = l_clahe_f + 1.2 * detail_fine + 0.6 * detail_edge
    l_sharp = np.clip(l_sharp_f, 0, 255).astype(np.uint8)

    # 9. Reassemble LAB channels
    lab_enhanced = cv2.merge((l_sharp, a, b))
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 10. Blend the enhanced BGR with pure white using the feather mask
    white_bg = np.ones_like(enhanced_bgr) * 255
    final_result = (enhanced_bgr * feather_mask + white_bg * (1.0 - feather_mask)).astype(np.uint8)

    # 11. Composite the back view image if available
    if back_view_img is not None:
        h_u, w_u = final_result.shape[:2]
        
        # Inset size: 22% of the main image width
        inset_w = int(w_u * 0.22)
        inset_h = int(inset_w * back_view_img.shape[0] / back_view_img.shape[1])
        
        inset_resized = cv2.resize(back_view_img, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
        
        # Add a thin grey border around the inset
        border_thickness = 2
        inset_bordered = cv2.copyMakeBorder(
            inset_resized, 
            border_thickness, border_thickness, border_thickness, border_thickness, 
            cv2.BORDER_CONSTANT, value=[220, 220, 220]
        )
        
        inset_h_b, inset_w_b = inset_bordered.shape[:2]
        
        # Position at bottom-right with a 4% margin from the edges
        margin_x = int(w_u * 0.04)
        margin_y = int(h_u * 0.04)
        
        start_x = w_u - inset_w_b - margin_x
        inset_y = h_u - inset_h_b - margin_y
        
        # Position text above the inset box
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8 * (w_u / 1200.0)
        font_scale = max(0.5, min(font_scale, 1.5))
        thickness = max(1, int(2 * (w_u / 1200.0)))
        
        text = "BACK VIEW :"
        text_x = start_x
        text_y = inset_y - 12
        
        if inset_y > 0 and start_x > 0:
            # Draw back view text in deep premium red (BGR: 40, 40, 230)
            cv2.putText(final_result, text, (text_x, text_y), font, font_scale, (40, 40, 230), thickness, cv2.LINE_AA)
            
            # Place inset
            final_result[inset_y:inset_y+inset_h_b, start_x:start_x+inset_w_b] = inset_bordered

    if output_path:
        cv2.imwrite(output_path, final_result)
        
    return final_result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Full-Resolution Jewelry Enhancer")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Path to save output")
    parser.add_argument("--s_thresh", type=int, default=14, help="Saturation threshold")
    parser.add_argument("--upscale", type=int, choices=[1, 2, 4], default=1, help="Upscale factor (1, 2, or 4)")
    parser.add_argument("--method", choices=["lanczos", "fsrcnn", "edsr"], default="lanczos", help="Upscale method")
    
    args = parser.parse_args()
    
    try:
        enhance_jewelry_image(args.input, args.output, s_thresh=args.s_thresh, upscale_factor=args.upscale, upscale_method=args.method)
        print(f"Success: Processed image saved to {args.output}")
    except Exception as e:
        print(f"Error: {e}")
