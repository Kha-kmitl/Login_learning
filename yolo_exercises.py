"""
YOLO and OpenCV Learning Exercises
==================================

Practice exercises for students to learn YOLO and OpenCV concepts.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

class YOLOExercises:
    def __init__(self):
        self.model = YOLO('yolo11n.pt')
        print("📚 YOLO Learning Exercises Initialized!")
    
    def exercise_1_count_objects(self):
        """
        Exercise 1: Count specific objects in an image
        Goal: Learn to filter detections by class
        """
        print("\n📝 Exercise 1: Object Counting")
        print("-" * 40)
        print("Task: Create a function that counts how many 'person' objects are detected")
        
        # Create test image with multiple rectangles (might be detected as people)
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255
        
        # Draw multiple rectangular shapes
        for i in range(3):
            x = 100 + i * 150
            cv2.rectangle(img, (x, 100), (x+80, 300), (100, 100, 255), -1)
            cv2.putText(img, f"Shape {i+1}", (x, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        results = self.model(img)
        
        # TODO: Students should implement this function
        def count_objects_by_class(results, target_class):
            """
            Count how many objects of a specific class were detected
            
            Args:
                results: YOLO detection results
                target_class: string name of class to count (e.g., 'person')
            
            Returns:
                int: number of objects found
            """
            # STUDENT TASK: Implement this function
            count = 0
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        class_name = self.model.names[int(box.cls[0])]
                        if class_name == target_class:
                            count += 1
            return count
        
        # Test the function
        person_count = count_objects_by_class(results, 'person')
        print(f"🔍 Detection Results:")
        print(f"   Persons detected: {person_count}")
        
        # Show all detections
        for result in results:
            if result.boxes is not None:
                print(f"   Total detections: {len(result.boxes)}")
                for box in result.boxes:
                    class_name = self.model.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    print(f"     - {class_name}: {confidence:.2f}")
        
        # Display result
        annotated = results[0].plot()
        cv2.imshow("Exercise 1: Object Counting", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def exercise_2_confidence_analysis(self):
        """
        Exercise 2: Analyze confidence scores
        Goal: Understand confidence thresholds and their effects
        """
        print("\n📝 Exercise 2: Confidence Analysis")
        print("-" * 40)
        print("Task: Compare detection results with different confidence thresholds")
        
        # Create test image
        img = np.ones((300, 500, 3), dtype=np.uint8) * 240
        cv2.putText(img, "Confidence Test", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        results = self.model(img)
        
        # Test different confidence thresholds
        thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
        
        print("🎯 Confidence Threshold Analysis:")
        for threshold in thresholds:
            count = 0
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    if float(box.conf[0]) >= threshold:
                        count += 1
            print(f"   Threshold {threshold}: {count} detections")
        
        # STUDENT TASK: What's the optimal threshold?
        print("\n🤔 Think about it:")
        print("   - Why do lower thresholds give more detections?")
        print("   - What are the trade-offs between precision and recall?")
        print("   - When would you use a high vs low threshold?")
    
    def exercise_3_bounding_box_math(self):
        """
        Exercise 3: Bounding box calculations
        Goal: Understand coordinate systems and box properties
        """
        print("\n📝 Exercise 3: Bounding Box Mathematics")
        print("-" * 40)
        print("Task: Calculate bounding box properties")
        
        # Create test image with known shape
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (200, 150), (400, 250), (0, 255, 0), -1)
        cv2.putText(img, "Green Rectangle", (210, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        results = self.model(img)
        
        print("📐 Bounding Box Analysis:")
        
        # STUDENT TASK: Implement these calculations
        def analyze_bounding_box(box_coords):
            """
            Calculate properties of a bounding box
            
            Args:
                box_coords: [x1, y1, x2, y2] coordinates
            
            Returns:
                dict: box properties
            """
            x1, y1, x2, y2 = box_coords
            
            width = x2 - x1
            height = y2 - y1
            area = width * height
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            aspect_ratio = width / height
            
            return {
                'width': width,
                'height': height,
                'area': area,
                'center': (center_x, center_y),
                'aspect_ratio': aspect_ratio
            }
        
        for result in results:
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    coords = box.xyxy[0].cpu().numpy()
                    class_name = self.model.names[int(box.cls[0])]
                    
                    props = analyze_bounding_box(coords)
                    
                    print(f"   Detection {i+1} ({class_name}):")
                    print(f"     Coordinates: [{coords[0]:.0f}, {coords[1]:.0f}, {coords[2]:.0f}, {coords[3]:.0f}]")
                    print(f"     Width: {props['width']:.0f} pixels")
                    print(f"     Height: {props['height']:.0f} pixels")
                    print(f"     Area: {props['area']:.0f} square pixels")
                    print(f"     Center: ({props['center'][0]:.0f}, {props['center'][1]:.0f})")
                    print(f"     Aspect Ratio: {props['aspect_ratio']:.2f}")
        
        # Display with annotations
        annotated = results[0].plot()
        cv2.imshow("Exercise 3: Bounding Box Math", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def exercise_4_real_world_application(self):
        """
        Exercise 4: Real-world application simulation
        Goal: Apply YOLO to a practical scenario
        """
        print("\n📝 Exercise 4: Real-World Application")
        print("-" * 40)
        print("Scenario: Building a simple security system")
        print("Task: Detect and alert when people are present")
        
        def security_monitor(image, alert_threshold=1):
            """
            Security monitoring function
            
            Args:
                image: input image
                alert_threshold: minimum number of people to trigger alert
            
            Returns:
                dict: monitoring results
            """
            results = self.model(image, verbose=False)
            
            people_count = 0
            all_detections = []
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        class_name = self.model.names[int(box.cls[0])]
                        confidence = float(box.conf[0])
                        
                        all_detections.append({
                            'class': class_name,
                            'confidence': confidence,
                            'coords': box.xyxy[0].cpu().numpy().tolist()
                        })
                        
                        if class_name == 'person' and confidence > 0.5:
                            people_count += 1
            
            alert = people_count >= alert_threshold
            
            return {
                'people_detected': people_count,
                'alert_triggered': alert,
                'all_detections': all_detections,
                'timestamp': 'simulated_time'
            }
        
        # Test with different scenarios
        scenarios = [
            ("Empty room", np.ones((300, 400, 3), dtype=np.uint8) * 200),
            ("Room with objects", self._create_room_with_objects()),
        ]
        
        for scenario_name, test_image in scenarios:
            print(f"\n🔍 Testing: {scenario_name}")
            result = security_monitor(test_image)
            
            print(f"   People detected: {result['people_detected']}")
            print(f"   Alert triggered: {'🚨 YES' if result['alert_triggered'] else '✅ NO'}")
            print(f"   Total detections: {len(result['all_detections'])}")
            
            # Show the test image
            cv2.imshow(f"Security Test: {scenario_name}", test_image)
            cv2.waitKey(2000)  # Show for 2 seconds
        
        cv2.destroyAllWindows()
        
        print("\n🎯 Extension Ideas:")
        print("   - Add timestamp logging")
        print("   - Save images when alerts trigger")
        print("   - Count different object types")
        print("   - Add email/SMS notifications")
    
    def _create_room_with_objects(self):
        """Helper function to create a room scene"""
        img = np.ones((400, 600, 3), dtype=np.uint8) * 220
        
        # Add some furniture-like objects
        cv2.rectangle(img, (50, 300), (150, 380), (139, 69, 19), -1)  # Table
        cv2.rectangle(img, (400, 250), (450, 380), (139, 69, 19), -1)  # Chair
        cv2.circle(img, (300, 100), 30, (0, 0, 255), -1)  # Clock
        
        # Add text labels
        cv2.putText(img, "Living Room", (200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.putText(img, "Table", (60, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, "Chair", (405, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return img

def main():
    """Run the learning exercises"""
    print("🎓 YOLO and OpenCV Learning Exercises")
    print("=" * 50)
    print("Complete these exercises to master YOLO concepts!")
    
    exercises = YOLOExercises()
    
    exercise_menu = [
        ("1", "Object Counting", exercises.exercise_1_count_objects),
        ("2", "Confidence Analysis", exercises.exercise_2_confidence_analysis),
        ("3", "Bounding Box Mathematics", exercises.exercise_3_bounding_box_math),
        ("4", "Real-World Application", exercises.exercise_4_real_world_application),
    ]
    
    print("\nAvailable exercises:")
    for code, name, _ in exercise_menu:
        print(f"  {code}. {name}")
    
    while True:
        choice = input("\nSelect exercise (1-4) or 'q' to quit: ").strip()
        
        if choice == 'q':
            print("🎉 Great job learning YOLO and OpenCV!")
            break
            
        for code, name, func in exercise_menu:
            if choice == code:
                try:
                    func()
                    print(f"✅ Exercise '{name}' completed!")
                except Exception as e:
                    print(f"❌ Error in exercise: {e}")
                break
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()