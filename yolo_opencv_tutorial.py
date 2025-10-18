"""
YOLOv11n and OpenCV Tutorial for Teaching
==========================================

This script demonstrates how to use YOLOv11n (YOLO11 nano) with OpenCV for:
1. Object detection on images
2. Real-time webcam detection
3. Video processing
4. Understanding YOLO outputs and visualization

Author: Teaching Assistant
Date: October 2025
"""

import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path
import time

class YOLOTeacher:
    def __init__(self):
        """Initialize YOLO model and OpenCV settings"""
        print("🚀 Initializing YOLOv11n model...")
        # Load YOLOv11n model (lightweight version perfect for learning)
        self.model = YOLO('yolo11n.pt')  # Downloads automatically if not present
        
        # Define colors for different classes (BGR format for OpenCV)
        self.colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        print("✅ Model loaded successfully!")
        print(f"📊 Model can detect {len(self.model.names)} different classes")
        
    def detect_image(self, image_path, save_result=True):
        """
        Detect objects in a single image
        
        Args:
            image_path (str): Path to the input image
            save_result (bool): Whether to save the annotated result
        """
        print(f"\n🔍 Analyzing image: {image_path}")
        
        # Read image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image {image_path}")
            return
            
        # Get original image dimensions
        height, width = image.shape[:2]
        print(f"📏 Image dimensions: {width}x{height}")
        
        # Run YOLO detection
        results = self.model(image)
        
        # Process results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                print(f"🎯 Found {len(boxes)} objects:")
                
                for i, box in enumerate(boxes):
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Get confidence and class
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    
                    print(f"  {i+1}. {class_name}: {confidence:.2f} at [{x1},{y1},{x2},{y2}]")
                    
                    # Choose color based on class
                    color = self.colors[class_id % len(self.colors)]
                    
                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    
                    # Prepare label text
                    label = f"{class_name}: {confidence:.2f}"
                    
                    # Get text size for background rectangle
                    (text_width, text_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                    )
                    
                    # Draw background rectangle for text
                    cv2.rectangle(
                        image, 
                        (x1, y1 - text_height - 10), 
                        (x1 + text_width, y1), 
                        color, 
                        -1
                    )
                    
                    # Draw text
                    cv2.putText(
                        image, 
                        label, 
                        (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (255, 255, 255), 
                        2
                    )
        
        # Display result
        self._display_image(image, "YOLO Detection Results")
        
        # Save result if requested
        if save_result:
            output_path = f"detected_{Path(image_path).name}"
            cv2.imwrite(output_path, image)
            print(f"💾 Result saved as: {output_path}")
            
        return image
    
    def detect_webcam(self, camera_index=0):
        """
        Real-time object detection using webcam
        
        Args:
            camera_index (int): Camera index (usually 0 for default camera)
        """
        print(f"\n📹 Starting webcam detection (Camera {camera_index})")
        print("Press 'q' to quit, 's' to save current frame")
        
        # Initialize webcam
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera {camera_index}")
            return
            
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        fps_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame from camera")
                break
                
            frame_count += 1
            
            # Run YOLO detection
            results = self.model(frame, verbose=False)  # verbose=False to reduce console output
            
            # Process and draw results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get coordinates and info
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]
                        
                        # Only show detections with confidence > 0.5
                        if confidence > 0.5:
                            color = self.colors[class_id % len(self.colors)]
                            
                            # Draw bounding box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            
                            # Draw label
                            label = f"{class_name}: {confidence:.2f}"
                            cv2.putText(
                                frame, 
                                label, 
                                (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 
                                0.5, 
                                color, 
                                2
                            )
            
            # Calculate and display FPS
            if frame_count % 30 == 0:  # Update FPS every 30 frames
                fps_end_time = time.time()
                fps = 30 / (fps_end_time - fps_start_time)
                fps_start_time = fps_end_time
                
            if 'fps' in locals():
                cv2.putText(
                    frame, 
                    f"FPS: {fps:.1f}", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, 
                    (0, 255, 0), 
                    2
                )
            
            # Show frame
            cv2.imshow('YOLOv11n Real-time Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"webcam_capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Frame saved as: {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Webcam detection stopped")
    
    def detect_video(self, video_path, save_result=True):
        """
        Process a video file for object detection
        
        Args:
            video_path (str): Path to input video
            save_result (bool): Whether to save the processed video
        """
        print(f"\n🎬 Processing video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error: Could not open video {video_path}")
            return
            
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup video writer if saving
        if save_result:
            output_path = f"detected_{Path(video_path).name}"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_num = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_num += 1
            print(f"\rProcessing frame {frame_num}/{total_frames}", end="")
            
            # Run detection
            results = self.model(frame, verbose=False)
            
            # Draw results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]
                        
                        if confidence > 0.5:
                            color = self.colors[class_id % len(self.colors)]
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            
                            label = f"{class_name}: {confidence:.2f}"
                            cv2.putText(
                                frame, 
                                label, 
                                (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 
                                0.5, 
                                color, 
                                2
                            )
            
            # Write frame if saving
            if save_result:
                out.write(frame)
            
            # Show frame (optional - comment out for faster processing)
            cv2.imshow('Video Processing', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        print(f"\n✅ Video processing complete!")
        
        # Cleanup
        cap.release()
        if save_result:
            out.release()
            print(f"💾 Processed video saved as: {output_path}")
        cv2.destroyAllWindows()
    
    def explain_model(self):
        """Explain YOLO model details for educational purposes"""
        print("\n📚 YOLOv11n Model Information:")
        print("=" * 50)
        print(f"🏷️  Model Name: YOLOv11n (nano version)")
        print(f"📦 Total Classes: {len(self.model.names)}")
        print(f"🎯 Detection Method: Single-shot object detection")
        print(f"⚡ Speed: Very fast (optimized for real-time)")
        print(f"📏 Input Size: 640x640 pixels (default)")
        
        print(f"\n🏷️  Detectable Classes:")
        for i, (class_id, class_name) in enumerate(self.model.names.items()):
            if i % 4 == 0:
                print()
            print(f"{class_id:2d}:{class_name:15s}", end=" ")
        print("\n")
        
        print("🔍 How YOLO Works:")
        print("  1. Input image is divided into a grid")
        print("  2. Each grid cell predicts bounding boxes")
        print("  3. Each box has confidence score and class probabilities")
        print("  4. Non-maximum suppression removes duplicate detections")
        print("  5. Final boxes are drawn with class labels")
    
    def _display_image(self, image, window_name="Image", max_width=1200, max_height=800):
        """Display image with proper scaling"""
        height, width = image.shape[:2]
        
        # Scale image if too large
        if width > max_width or height > max_height:
            scale = min(max_width/width, max_height/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
            
        cv2.imshow(window_name, image)
        print("👁️  Press any key to close the image window")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Teaching Examples and Demonstrations
def main():
    """Main function demonstrating YOLOv11n usage"""
    print("🎓 YOLOv11n + OpenCV Teaching Tutorial")
    print("=" * 50)
    
    # Initialize teacher
    teacher = YOLOTeacher()
    
    # Show model information
    teacher.explain_model()
    
    print("\n📋 Available Demo Options:")
    print("1. 📹 Webcam real-time detection")
    print("2. 🖼️  Image detection (provide your own image)")
    print("3. 🎬 Video detection (provide your own video)")
    print("4. 📊 Create sample test image")
    
    while True:
        choice = input("\nEnter your choice (1-4) or 'q' to quit: ").strip()
        
        if choice == 'q':
            print("👋 Thanks for learning about YOLO!")
            break
        elif choice == '1':
            teacher.detect_webcam()
        elif choice == '2':
            image_path = input("Enter path to your image: ").strip()
            if image_path and Path(image_path).exists():
                teacher.detect_image(image_path)
            else:
                print("❌ Image not found. Please check the path.")
        elif choice == '3':
            video_path = input("Enter path to your video: ").strip()
            if video_path and Path(video_path).exists():
                teacher.detect_video(video_path)
            else:
                print("❌ Video not found. Please check the path.")
        elif choice == '4':
            create_sample_image()
        else:
            print("❌ Invalid choice. Please try again.")

def create_sample_image():
    """Create a sample image with various shapes for testing"""
    print("🎨 Creating sample test image...")
    
    # Create blank image
    img = np.ones((600, 800, 3), dtype=np.uint8) * 255  # White background
    
    # Draw various shapes and objects
    # Rectangle (might be detected as various objects)
    cv2.rectangle(img, (50, 50), (200, 150), (0, 255, 0), -1)
    
    # Circle
    cv2.circle(img, (400, 300), 80, (255, 0, 0), -1)
    
    # Triangle
    pts = np.array([[600, 100], [650, 200], [550, 200]], np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 255))
    
    # Add some text
    cv2.putText(img, "Sample Test Image", (250, 500), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "For YOLO Detection", (270, 540), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
    
    # Save image
    filename = "sample_test_image.jpg"
    cv2.imwrite(filename, img)
    print(f"✅ Sample image created: {filename}")
    
    # Display the image
    cv2.imshow("Sample Test Image", img)
    print("👁️  Press any key to close")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()