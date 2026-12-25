import numpy as np
import math


class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    END = '\033[0m'


def calculate_angle(point_a, point_b, point_c):
    """
    Calculate angle in degrees between 3 points
    point_b is the vertex (where the angle is)
    """


    first = point_a
    middle = point_b
    last = point_c


    a = np.array([first.x, first.y])
    b = np.array([middle.x, middle.y])
    c = np.array([last.x, last.y])


    vector_1 = a - b
    vector_2 = b - c
    dot_product = np.dot(vector_1, vector_2)
    norm_v1 = np.linalg.norm(vector_1)
    norm_v2 = np.linalg.norm(vector_2)


    cosine_theta = np.clip(dot_product / (norm_v1 * norm_v2), -1.0, 1.0)
    angle_radians = np.arccos(cosine_theta)
    angle_degrees = np.degrees(angle_radians)


    return angle_degrees


def calculate_all_angles(landmarks):
    """
    Calculate all important joint angles from landmarks
   
    Args:
        landmarks: MediaPipe pose landmarks object
   
    Returns:
        dictionary with all angles
    """
   
    # Extract all the landmarks we need
    nose = landmarks.landmark[0]
   
    # LEFT SIDE
    l_eye = landmarks.landmark[2]
    l_shoulder = landmarks.landmark[11]
    l_elbow = landmarks.landmark[13]
    l_wrist = landmarks.landmark[15]
    l_hip = landmarks.landmark[23]
    l_knee = landmarks.landmark[25]
    l_ankle = landmarks.landmark[27]
   
    # RIGHT SIDE
    r_eye = landmarks.landmark[5]
    r_shoulder = landmarks.landmark[12]
    r_elbow = landmarks.landmark[14]
    r_wrist = landmarks.landmark[16]
    r_hip = landmarks.landmark[24]
    r_knee = landmarks.landmark[26]
    r_ankle = landmarks.landmark[28]
   
    # Now calculate ALL angles
    angles = {
        # ===== NECK =====
        "NECK": calculate_angle(l_shoulder, nose, r_shoulder),
       
        # ===== ELBOWS (shoulder → elbow → wrist) =====
        "LEFT ELBOW": calculate_angle(l_shoulder, l_elbow, l_wrist),
        "RIGHT ELBOW": calculate_angle(r_shoulder, r_elbow, r_wrist),
       
        # ===== SHOULDERS (elbow → shoulder → hip) =====
        "LEFT SHOULDER": calculate_angle(l_elbow, l_shoulder, l_hip),
        "RIGHT SHOULDER": calculate_angle(r_elbow, r_shoulder, r_hip),
       
        # ===== WRISTS (elbow → wrist → ... arm extension) =====
        "LEFT WRIST": calculate_angle(l_elbow, l_wrist, r_wrist),
        "RIGHT WRIST": calculate_angle(r_elbow, r_wrist, l_wrist),
       
        # ===== HIPS (shoulder → hip → knee) =====
        "LEFT HIP": calculate_angle(l_shoulder, l_hip, l_knee),
        "RIGHT HIP": calculate_angle(r_shoulder, r_hip, r_knee),
       
        # ===== KNEES (hip → knee → ankle) =====
        "LEFT KNEE": calculate_angle(l_hip, l_knee, l_ankle),
        "RIGHT KNEE": calculate_angle(r_hip, r_knee, r_ankle),
       
        # ===== ANKLES (knee → ankle → ... foot) =====
        "LEFT ANKLE": calculate_angle(l_knee, l_ankle, l_wrist),
        "RIGHT ANKLE": calculate_angle(r_knee, r_ankle, r_wrist),
       
        # ===== BODY POSTURE =====
        # LEFT SIDE ANGLE: left shoulder -> left hip -> left knee (left side of body)
        "LEFT SIDE ANGLE": calculate_angle(l_shoulder, l_hip, l_knee),
        # RIGHT SIDE ANGLE: right shoulder -> right hip -> right knee (right side of body)
        "RIGHT SIDE ANGLE": calculate_angle(r_shoulder, r_hip, r_knee),
    }
   
    return angles


def is_body_part_visible(landmarks, body_part):
    """Check if a body part is visible in the frame based on visibility threshold"""
    landmark_indices = {
        "NECK": [11, 12, 0],
        "LEFT ELBOW": [11, 13, 15],
        "RIGHT ELBOW": [12, 14, 16],
        "LEFT SHOULDER": [13, 11, 23],
        "RIGHT SHOULDER": [14, 12, 24],
        "LEFT WRIST": [13, 15, 16],
        "RIGHT WRIST": [14, 16, 15],
        "LEFT HIP": [11, 23, 25],
        "RIGHT HIP": [12, 24, 26],
        "LEFT KNEE": [23, 25, 27],
        "RIGHT KNEE": [24, 26, 28],
        "LEFT ANKLE": [25, 27, 15],
        "RIGHT ANKLE": [26, 28, 16],
        "LEFT SIDE ANGLE": [11, 23, 25],
        "RIGHT SIDE ANGLE": [12, 24, 26],
    }
   
    indices = landmark_indices.get(body_part, [])
   
    # Check if ALL landmarks for this body part are visible
    for idx in indices:
        if landmarks.landmark[idx].visibility < 0.5:
            return False
    return True


def compare_poses(webcam_landmarks, video_landmarks):
    """Compare angles between two skeletons"""
    webcam_angles = calculate_all_angles(webcam_landmarks)
    video_angles = calculate_all_angles(video_landmarks)


    differences_dict = {}
    for body_part in webcam_angles:
        webcam_angle = webcam_angles[body_part]
        video_angle = video_angles[body_part]
        diff = abs(webcam_angle - video_angle)
        differences_dict[body_part] = diff


    similarities_dict = {}
    visibility_dict = {}  # Track which parts are visible
   
    for body_part in webcam_angles:
        # Check if body part is visible
        body_part_visible = is_body_part_visible(webcam_landmarks, body_part)
        visibility_dict[body_part] = body_part_visible
       
        if not body_part_visible:
            # Not visible = 0 accuracy (will show as gray)
            similarities_dict[body_part] = 0
        else:
            # Accuracy: the smaller the difference, the higher the accuracy
            accuracy = max(0, 100 - (differences_dict[body_part] * 2))
            similarities_dict[body_part] = accuracy


    feedback_dict = {}
    for body_part in differences_dict:
        # Pass visibility status to feedback
        feedback_dict[body_part] = get_feedback(
            similarities_dict[body_part],
            body_part,
            webcam_angles[body_part],
            video_angles[body_part],
            visibility_dict[body_part]
        )


    overall_accuracy = sum(similarities_dict.values()) / len(similarities_dict) if similarities_dict else 0


    if overall_accuracy >= 90:
        overall_message = f"{Colors.GREEN}Excellent work! You're matching the form perfectly!{Colors.END}"
    elif overall_accuracy >= 75:
        overall_message = f"{Colors.GREEN}Good job! You're close to perfect form.{Colors.END}"
    elif overall_accuracy >= 60:
        overall_message = f"{Colors.YELLOW}Keep working! Small adjustments needed.{Colors.END}"
    elif overall_accuracy >= 40:
        overall_message = f"{Colors.YELLOW}Major correction needed!{Colors.END}"
    elif overall_accuracy >= 20:
        overall_message = f"{Colors.RED}Come on bro... are you even trying{Colors.END}"
    else:
        overall_message = f"{Colors.RED}Son...{Colors.END}"


    print(f"{overall_message}")


    return {
        "webcam_angles": webcam_angles,
        "video_angles": video_angles,
        "differences": differences_dict,
        "similarities": similarities_dict,
        "feedback": feedback_dict,
        "overall_accuracy": overall_accuracy,
        "overall_message": overall_message
    }


def get_feedback(accuracy_percentage, body_part, webcam_angle, video_angle, is_visible):
    """accuracy_percentage is 0-100"""


    # If not visible, return GRAY feedback (no red)
    if not is_visible:
        return f"[NOT VISIBLE] {body_part}: 0.0% - Body part not in frame"


    diff = webcam_angle - video_angle
    direction_feedback = ""


    if abs(diff) > 20:  # Only give direction if more than 20° off
        if diff > 0:  # User's angle is too big
            if "elbow" in body_part.lower():
                direction_feedback = " -> Straighten your arm more"
            elif "shoulder" in body_part.lower():
                direction_feedback = " -> Bring your shoulder closer to body"
            elif "knee" in body_part.lower():
                direction_feedback = " -> Straighten your leg more"
            elif "hip" in body_part.lower():
                direction_feedback = " -> Reduce the bend"
            elif "wrist" in body_part.lower():
                direction_feedback = " -> Extend your arm more"
            elif "ankle" in body_part.lower():
                direction_feedback = " -> Point your foot more"
            elif "side angle" in body_part.lower():
                direction_feedback = " -> Reduce the angle"
        else:  # User's angle is too small
            if "elbow" in body_part.lower():
                direction_feedback = " -> Bend your arm more"
            elif "shoulder" in body_part.lower():
                direction_feedback = " -> Open your shoulder more"
            elif "knee" in body_part.lower():
                direction_feedback = " -> Bend your knee more"
            elif "hip" in body_part.lower():
                direction_feedback = " -> Increase the bend"
            elif "wrist" in body_part.lower():
                direction_feedback = " -> Flex your wrist more"
            elif "ankle" in body_part.lower():
                direction_feedback = " -> Flex your foot more"
            elif "side angle" in body_part.lower():
                direction_feedback = " -> Increase the angle"


    # Generate base feedback based on accuracy
    if accuracy_percentage >= 90:
        return f"{Colors.GREEN}[PERFECT] {body_part}: {accuracy_percentage:.1f}% - Perfect form!{direction_feedback}{Colors.END}"
    elif accuracy_percentage >= 75:
        return f"{Colors.GREEN}[GOOD] {body_part}: {accuracy_percentage:.1f}% - Good form!{direction_feedback}{Colors.END}"
    elif accuracy_percentage >= 60:
        return f"{Colors.YELLOW}[OK] {body_part}: {accuracy_percentage:.1f}% - Minor adjustment{direction_feedback}{Colors.END}"
    elif accuracy_percentage >= 40:
        return f"{Colors.YELLOW}[WARNING] {body_part}: {accuracy_percentage:.1f}% - Needs correction{direction_feedback}{Colors.END}"
    else:
        return f"{Colors.RED}[BAD] {body_part}: {accuracy_percentage:.1f}% - Major correction needed{direction_feedback}{Colors.END}"

