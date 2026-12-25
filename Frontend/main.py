import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = PROJECT_ROOT / "PT_SidewaysLie.mp4"
sys.path.insert(0, str(PROJECT_ROOT / "Backend"))


class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    END = '\033[0m'

from calc_angle import compare_poses
import cv2
import mediapipe as mp
import numpy as np
import re
import time


# makes two media pipe pose instances separately
if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Copy the reference video to: {VIDEO_PATH}")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# pose detector for webcam
pose_webcam = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# pose detector for video
pose_video = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# opens webcam
cap_webcam = cv2.VideoCapture(0)
cap_video = cv2.VideoCapture(str(VIDEO_PATH))


TARGET_WIDTH = 640
TARGET_HEIGHT = 480
PANEL_HEIGHT = 900


# stores the landmarks for backend later
webcam_landmarks = None
video_landmarks = None


# Refresh rate control
ANALYSIS_UPDATE_INTERVAL = 5
last_analysis_time = time.time()


# Store current results - KEEPS COLOR BETWEEN UPDATES
current_results = None


# output text from backend here !!
backend_text = [
    "Analysis Panel",
    "─" * 50,
    "Ready to receive data...",
    "",
    "Metrics will appear here:",
    "- Joint angles",
    "- Pose alignment",
    "- Exercise feedback"
]


def remove_color_codes(text):
    """Remove ANSI color codes from text"""
    ansi_escape = re.compile(r'\033\[[0-9;]*m')
    return ansi_escape.sub('', text)


def get_color_for_accuracy(accuracy):
    """Return BGR color tuple based on accuracy percentage"""
    if accuracy == 0:
        return (200, 200, 200)  # Gray for not visible/0 accuracy
    elif accuracy >= 90:
        return (0, 255, 0)  # Green
    elif accuracy >= 75:
        return (0, 255, 0)  # Green
    elif accuracy >= 60:
        return (0, 255, 255)  # Yellow
    elif accuracy >= 40:
        return (0, 255, 255)  # Yellow
    else:
        return (0, 0, 255)  # Red


def draw_text_panel(width, height, text_lines, overall_accuracy=None, individual_accuracies=None, person_detected=True):
    """Create a text panel with black background and colored text based on accuracy"""
    panel = np.zeros((height, width, 3), dtype=np.uint8)


    # adding border
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (3, 100, 120), 2)


    # Lighter gray color for neutral text
    gray_color = (200, 200, 200)
    # Darker gray for when person not detected
    no_person_gray = (100, 100, 100)


    # If person not detected, use darker gray for all text
    if not person_detected:
        text_color_default = no_person_gray
    else:
        text_color_default = gray_color


    # adding text
    y_offset = 30
    line_height = 18


    for i, line in enumerate(text_lines):
        y = y_offset + (i * line_height)
        if y < height - 20:
            # Determine color for this line
            text_color = text_color_default


            # If person not detected, use dark gray for everything
            if not person_detected:
                text_color = no_person_gray
            else:
                if "Overall Accuracy:" in line and overall_accuracy is not None:
                    text_color = get_color_for_accuracy(overall_accuracy)
                # Color the encouraging/discouraging message based on overall accuracy
                elif ("Excellent work" in line or "Good job" in line or
                      "Keep working" in line or "Major correction" in line or
                      "Come on bro" in line or "Son..." in line) and overall_accuracy is not None:
                    text_color = get_color_for_accuracy(overall_accuracy)
                # Color individual joint lines based on their accuracy
                elif individual_accuracies:
                    for body_part, accuracy in individual_accuracies.items():
                        if body_part in line:
                            text_color = get_color_for_accuracy(accuracy)
                            break
           
            cv2.putText(
                panel,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                text_color,
                1,
                cv2.LINE_AA
            )


    return panel


current_screen = "welcome"


def create_welcome_screen(width, height):
    screen = np.zeros((height, width, 3), dtype=np.uint8)
    screen[:] = (180, 0, 225)


    cv2.putText(screen, "Gary's Physio Mirror", (width//2 - 295, height//2 - 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 100), 3)
    cv2.putText(screen, "Real-Time Physical Therapy Pose Analysis", (width//2 - 320, height//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 200), 2)
    cv2.putText(screen, "PRESS SPACE TO START", (width//2 - 125, height//2 + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


    return screen


while True:
    if current_screen == "welcome":
        welcome = create_welcome_screen(1280, 720)
        cv2.imshow('Gary\'s Physio Mirror', welcome)


        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            cv2.destroyWindow('Gary\'s Physio Mirror')
            current_screen = "pose_comparison"


    elif current_screen == "pose_comparison":
        ret_webcam, frame_webcam = cap_webcam.read()
        ret_video, frame_video = cap_video.read()


        if not ret_video:
            cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_video, frame_video = cap_video.read()


        if not ret_webcam:
            break


        # make both frames the same size
        frame_webcam = cv2.resize(frame_webcam, (TARGET_WIDTH, TARGET_HEIGHT))
        frame_video = cv2.resize(frame_video, (TARGET_WIDTH, TARGET_HEIGHT))


        # processes the person
        image_rgb_webcam = cv2.cvtColor(frame_webcam, cv2.COLOR_BGR2RGB)
        results_webcam = pose_webcam.process(image_rgb_webcam)


        person_detected = False
        if results_webcam.pose_landmarks:
            person_detected = True
            webcam_landmarks = results_webcam.pose_landmarks


            # draw their skeleton
            mp_drawing.draw_landmarks(
                frame_webcam,
                results_webcam.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            cv2.putText(frame_webcam, "PERSON DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            webcam_landmarks = None
            current_results = None  # Clear results when person leaves
            cv2.putText(frame_webcam, "NO PERSON DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


        image_rgb_video = cv2.cvtColor(frame_video, cv2.COLOR_BGR2RGB)
        results_video = pose_video.process(image_rgb_video)


        if results_video.pose_landmarks:
            video_landmarks = results_video.pose_landmarks


            mp_drawing.draw_landmarks(
                frame_video,
                results_video.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
            )
            cv2.putText(frame_video, "PT REFERENCE", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        else:
            video_landmarks = None
            cv2.putText(frame_video, "NO PERSON IN VIDEO", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


        # ===== GET ANALYSIS RESULTS =====
        overall_accuracy = None
        individual_accuracies = {}
       
        current_time = time.time()
        if webcam_landmarks and video_landmarks and (current_time - last_analysis_time) >= ANALYSIS_UPDATE_INTERVAL:
            current_results = compare_poses(webcam_landmarks, video_landmarks)
            overall_accuracy = current_results["overall_accuracy"]
            individual_accuracies = current_results["similarities"]
            last_analysis_time = current_time


            backend_text = [
                "=========== OVERALL ANALYSIS ============",
                "",
                remove_color_codes(current_results["overall_message"]),
                f"Overall Accuracy: {current_results['overall_accuracy']:.1f}%",
                "",
                "========== INDIVIDUAL JOINT ANALYSIS ========",
                "",
            ]


            # Add feedback for each body part (remove colors)
            for body_part in current_results["feedback"]:
                backend_text.append(remove_color_codes(current_results["feedback"][body_part]))


        # KEEP COLORS BETWEEN UPDATES - use stored results
        elif person_detected and current_results:
            overall_accuracy = current_results["overall_accuracy"]
            individual_accuracies = current_results["similarities"]


        # 1. Side-by-side videos (top half)
        videos_combined = np.hstack((frame_webcam, frame_video))


        # 2. Create text panel (bottom half)
        text_panel = draw_text_panel(
            videos_combined.shape[1],
            PANEL_HEIGHT,
            backend_text,
            overall_accuracy,
            individual_accuracies,
            person_detected
        )


        # 3. Combine everything vertically
        full_display = np.vstack((videos_combined, text_panel))


        # Display
        cv2.imshow('Gary\'s Physio Mirror', full_display)


        # Press ESC to exit or 1/2/3 to change refresh rate
        key = cv2.waitKey(10) & 0xFF
        if key == ord('1'):
            ANALYSIS_UPDATE_INTERVAL = 1
            print("Refresh rate updated to 1 second")
        elif key == ord('2'):
            ANALYSIS_UPDATE_INTERVAL = 3
            print("Refresh rate updated to 3 seconds")
        elif key == ord('3'):
            ANALYSIS_UPDATE_INTERVAL = 5
            print("Refresh rate updated to 5 seconds")
        elif key == 27:
            break


# Cleanup
cap_webcam.release()
cap_video.release()
cv2.destroyAllWindows()

