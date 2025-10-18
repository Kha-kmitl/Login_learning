"""
Simple YOLO Examples for Beginners
===================================

This file contains simple, easy-to-understand examples for learning YOLO basics.
"""

import cv2
from ultralytics import YOLO
import numpy as np

def basic_image_detection():
    """
    Most basic example: detect objects in an image
    """
    print("🔥 Basic Image Detection Example")
    print("-" * 40)
    
    # 1. Load the YOLO model
    model = YOLO('yolo11n.pt')
    print("✅ Model loaded!")
    
    # 2. Create a simple test image (you can also use a real image file)
    # Create a white image
    test_image = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Draw some simple shapes
    cv2.rectangle(test_image, (100, 100), (200, 200), (0, 255, 0), -1)  # Green square
    cv2.circle(test_image, (400, 200), 50, (255, 0, 0), -1)              # Blue circle
    
    # 3. Run detection
    results = model(test_image)
    
    # 4. Show what was detected
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            print(f"Found {len(boxes)} objects!")
            for i, box in enumerate(boxes):
                class_name = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                print(f"  {i+1}. Detected: {class_name} (confidence: {confidence:.2f})")
        else:
            print("No objects detected")
    
    # 5. Display the image with detections
    annotated_image = results[0].plot()  # YOLO can draw the boxes for us!
    cv2.imshow("Basic Detection", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def simple_webcam_detection():
    """
    Simple webcam detection with minimal code
    """
    print("📹 Simple Webcam Detection")
    print("-" * 40)
    print("Press 'q' to quit")
    
    # Load model
    model = YOLO('yolo11n.pt')
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect objects
        results = model(frame, verbose=False)
        
        # Draw results on frame
        annotated_frame = results[0].plot()
        
        # Show frame
        cv2.imshow('Simple Webcam YOLO', annotated_frame)
        
        # Quit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

def understand_yolo_output():
    """
    Example to understand what YOLO returns
    """
    print("🔍 Understanding YOLO Output")
    print("-" * 40)
    
    model = YOLO('yolo11n.pt')
    
    # Create test image with text
    img = np.ones((300, 500, 3), dtype=np.uint8) * 200  # Gray background
    cv2.putText(img, "YOLO Learning", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Run detection
    results = model(img)
    
    print("📊 Raw YOLO Output Analysis:")
    for result in results:
        print(f"Result type: {type(result)}")
        print(f"Has boxes: {result.boxes is not None}")
        
        if result.boxes is not None:
            boxes = result.boxes
            print(f"Number of detections: {len(boxes)}")
            
            for i, box in enumerate(boxes):
                print(f"\nDetection {i+1}:")
                print(f"  📦 Bounding box coordinates: {box.xyxy[0].tolist()}")
                print(f"  🎯 Confidence score: {float(box.conf[0]):.3f}")
                print(f"  🏷️  Class ID: {int(box.cls[0])}")
                print(f"  📝 Class name: {model.names[int(box.cls[0])]}")
        else:
            print("No objects detected in this image")
    
    # Show available classes
    print(f"\n📚 Model can detect {len(model.names)} classes:")
    for class_id, class_name in list(model.names.items())[:10]:  # Show first 10
        print(f"  {class_id}: {class_name}")
    print("  ... and more!")

def custom_detection_with_confidence():
    """
    Example showing how to filter detections by confidence
    """
    print("⚙️ Custom Detection with Confidence Filtering")
    print("-" * 50)
    
    model = YOLO('yolo11n.pt')
    
    # Create test image
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (150, 150), (0, 100, 255), -1)
    cv2.putText(img, "Test Object", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Run detection
    results = model(img)
    
    # Manual processing with confidence threshold
    confidence_threshold = 0.5
    
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                confidence = float(box.conf[0])
                
                if confidence > confidence_threshold:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    class_name = model.names[int(box.cls[0])]
                    
                    print(f"✅ High confidence detection:")
                    print(f"   Class: {class_name}")
                    print(f"   Confidence: {confidence:.3f}")
                    print(f"   Box: [{x1}, {y1}, {x2}, {y2}]")
                    
                    # Draw custom box
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(img, f"{class_name}: {confidence:.2f}", 
                               (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    print(f"❌ Low confidence detection (confidence: {confidence:.3f}) - filtered out")
    
    cv2.imshow("Custom Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    """Run all simple examples"""
    print("🎓 Simple YOLO Examples for Learning")
    print("=" * 50)
    
    examples = [
        ("1", "Basic Image Detection", basic_image_detection),
        ("2", "Simple Webcam Detection", simple_webcam_detection),
        ("3", "Understand YOLO Output", understand_yolo_output),
        ("4", "Custom Detection with Confidence", custom_detection_with_confidence),
    ]
    
    print("Available examples:")
    for code, name, _ in examples:
        print(f"  {code}. {name}")
    
    while True:
        choice = input("\nEnter example number (1-4) or 'q' to quit: ").strip()
        
        if choice == 'q':
            break
            
        for code, name, func in examples:
            if choice == code:
                print(f"\n🚀 Running: {name}")
                try:
                    func()
                except Exception as e:
                    print(f"❌ Error: {e}")
                break
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    main()