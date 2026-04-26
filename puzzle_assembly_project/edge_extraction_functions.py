import cv2 as cv
import numpy as np
from collections import Counter
import itertools
import math

# --- הפונקציות שנותרו ללא שינוי (הלוגיקה הפנימית) ---
def most_frequent_color(image):
    pixels = image.reshape(-1, image.shape[-1])
    count = Counter(map(tuple, pixels))
    most_common = count.most_common(1)[0][0]
    return most_common

def create_mask(image, color):
    mask = np.all(image == color, axis=-1)
    return 1 - mask.astype(np.uint8)    

# --- שינוי ראשון: תמיכה בתמונה ישירה במקום נתיב ---
def extract_puzzle_pieces(input_data):
    """
    קלט: יכול להיות נתיב לקובץ (string) או אובייקט תמונה (numpy array)
    """
    if isinstance(input_data, str):
        image = cv.imread(input_data)
    else:
        image = input_data

    if image is None:
        return None, None, None

    mfc = most_frequent_color(image)
    mask = create_mask(image, mfc)

    kernel = np.ones((5,5), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return contours, image, mask

# --- פונקציות עזר נוספות (נשארות כפי שהן) ---
def and_operation(puzzle_piece, mask_piece):
    binary_image_3_channel = np.stack((mask_piece,)*3, axis=-1)
    result_image = np.bitwise_and(puzzle_piece, binary_image_3_channel * 255)
    return result_image

def get_border_mask(mask_piece):
    kernel = np.ones((3,3), np.uint8)
    eroded_mask = cv.erode(mask_piece, kernel, iterations = 1)
    border_mask = mask_piece - eroded_mask
    return border_mask

# ... (דילגתי על פונקציות המתמטיקה והמיון - הן נשארות זהות) ...
# [distance_px, sort_points, distance, edge_length_error, area_with_mask, 
#  find_largest_quadrilateral, get_corner_points_2, get_borders, 
#  get_border_color, keep_one_each_unit, align_border, average_of_points]

def distance_px(val1, val2): return abs(val1[0] - val2[0]) + abs(val1[1] - val2[1])
def sort_points(points):
    centroid = [sum(x) / len(points) for x in zip(*points)]
    def angle(point): return math.atan2(point[1] - centroid[1], point[0] - centroid[0])
    return sorted(points, key=angle)
def distance(x, y, a, b): return math.sqrt((a - x)**2 + (b - y)**2)

def edge_length_error(points):
    dist = []
    avg_dist = 0
    for i in range(0, len(points)):
        j = i - 1
        if j < 0: j = len(points) - 1
        tmp = distance(*points[i], *points[j])
        avg_dist += tmp
        dist.append(tmp)
    avg_dist /= 4
    error = 0
    for val in dist: error += abs(avg_dist - val)
    return error

def area_with_mask(points, mask_piece):
    height, width = mask_piece.shape
    tmp_mask = np.zeros((height, width), dtype=np.uint8)
    reversed_points = [[y,x] for x, y in points]
    points_array = np.array([reversed_points], dtype=np.int32)
    cv.fillPoly(tmp_mask, points_array, 1)
    bitwise_and_result = cv.bitwise_and(mask_piece, tmp_mask)
    return np.count_nonzero(bitwise_and_result)

def find_largest_quadrilateral(points, mask_piece):
    max_area = -1e10
    max_quad = points[:4]
    square_treshold = 100
    for quad in itertools.combinations(points, 4):
        quad = sort_points(quad)
        area = area_with_mask(quad, mask_piece)
        edges_error = edge_length_error(quad)
        area -= square_treshold * edges_error
        if area > max_area:
            max_area = area
            max_quad = quad
    return max_quad

def get_corner_points_2(border_mask, mask_piece):
    gray = np.float32(border_mask)
    gray = cv.GaussianBlur(gray, (7, 7), 0)
    gray = cv.GaussianBlur(gray, (7, 7), 0)
    dst = cv.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    dst = cv.dilate(dst, None)
    corner_mask = dst > 0.03 * dst.max()
    corner_points = []
    for i in range(corner_mask.shape[0]):
        for j in range(corner_mask.shape[1]):
            if(corner_mask[i, j]): corner_points.append((i, j))
    thresh = 20
    pot_points = {}
    for point in corner_points:
        x , y = point
        found = False
        keys_to_del = []
        for key, val in pot_points.items():
            if distance_px(point, key) <= thresh:
                if dst[x, y] > val:
                    keys_to_del.append(key)
                    pot_points[point] = dst[x, y]
                found = True
                break
        for key in keys_to_del: del pot_points[key]
        if not found: pot_points[point] = dst[x, y]
    return find_largest_quadrilateral(list(pot_points.keys()), mask_piece)

def get_borders(border_mask, mask_piece):
    border_indicies = np.where(border_mask == 255)
    border_indicies = list(zip(*border_indicies))
    corner_points = get_corner_points_2(border_mask, mask_piece)
    border_indicies = sort_points(border_indicies)
    border_indicies = np.array(border_indicies)
    border_corner_points = []
    for corner in corner_points:
        min_in = -1
        min_val = 10000
        for i, point in enumerate(border_indicies):
            dis = distance_px(point, corner)
            if(dis < min_val):
                min_val = dis
                min_in = i
        border_corner_points.append(min_in)
    borders = []
    border_corner_points.append(len(border_indicies))
    for i in range(len(border_corner_points) - 1):
        cur_border = []
        for j in range(border_corner_points[i], border_corner_points[i+1]):
            cur_border.append(border_indicies[j])
        if(i == len(border_corner_points) - 2):
            for j in range(0, border_corner_points[0]):
                cur_border.append(border_indicies[j])
        borders.append(np.array(cur_border))
    return borders, border_indicies[border_corner_points[0]]

def get_border_color(border, puzzle_piece):
    color = []
    for point in border: color.append(puzzle_piece[point[0], point[1]])
    return color

def keep_one_each_unit(border, axis):
    i = axis%2
    points = {}
    for point in border:
        key = point[i]
        val = point[1-i]
        if key in points.keys(): points[key].append(val)
        else: points[key] = [val]
    new_border = []
    for key, val in points.items():
        new_point = np.zeros(2, dtype=int)
        new_point[i] = key
        tmp = min(val) if (axis == 0 or axis == 3) else max(val)
        new_point[1-i] = tmp
        new_border.append(new_point)
    new_border = np.array(new_border)
    sorted_indices = np.argsort(new_border[:, i])[::-1] if (axis < 2) else np.argsort(new_border[:, i])
    return new_border[sorted_indices]

def align_border(border):
    border = np.array(border)
    dx = border[-1][0] - border[0][0]
    dy = border[-1][1] - border[0][1]
    angle = np.arctan2(dy, dx)
    rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.dot(border - border[0], rotation_matrix)

def average_of_points(points):
    y_values = np.array(points)[:, 1]
    return np.min(y_values), np.max(y_values), np.mean(y_values)


# --- שינוי שני: התאמת הפונקציה המרכזית ---
def edge_extraction(input_data):
    """
    מקבלת תמונה ישירה ומחזירה את נתוני הפאזל
    """
    contours, image, mask = extract_puzzle_pieces(input_data)
    
    if contours is None:
        return [], [], []

    pieces_borders = []
    puzzle_pieces = []
    puzzle_pieces_top_left_corner = []

    for i, contour in enumerate(contours):
        x, y, w, h = cv.boundingRect(contour)
        
        # הוספת הגנה קטנה על חיתוך התמונה
        y_start, y_end = max(0, y-3), min(image.shape[0], y+h+3)
        x_start, x_end = max(0, x-3), min(image.shape[1], x+w+3)
        
        puzzle_piece = image[y_start:y_end, x_start:x_end]
        mask_piece = mask[y_start:y_end, x_start:x_end] * 255

        masked_piece = and_operation(image[y:y+h, x:x+w], mask[y:y+h, x:x+w])
        puzzle_pieces.append(masked_piece)

        border_mask = get_border_mask(mask_piece)
        tmp_borders, left_corner = get_borders(border_mask, mask_piece)
        puzzle_pieces_top_left_corner.append(left_corner)

        colors_border=[]
        for j in range(len(tmp_borders)):
            colors_border.append(get_border_color(tmp_borders[j], puzzle_piece))
            tmp_borders[j] = keep_one_each_unit(tmp_borders[j], j)

        borders = {
            "border": tmp_borders,
            "aligned_border": [],
            "border_type": [],
            "colors_border": colors_border
        }

        for j, border in enumerate(borders["border"]):
            aligned_border = align_border(border)
            borders["aligned_border"].append(aligned_border)
            min_val, max_val, _ = average_of_points(aligned_border)
            dif = max_val - min_val
            edge_type = 2 if dif <= 10 else (1 if min_val <= -25 else 0)
            borders["border_type"].append(edge_type)
            
        pieces_borders.append(borders)

    return pieces_borders, puzzle_pieces, puzzle_pieces_top_left_corner