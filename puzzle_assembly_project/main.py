import cv2 as cv
from .edge_extraction_functions import edge_extraction
from .match_and_order_with_sift import get_classified_pieces, order_pieces

def solve_puzzle_logic(input_image):
    # שימוש ישיר בתמונה שהגיעה מהשרת
    pieces_borders, puzzle_pieces, puzzle_pieces_top_left_corner = edge_extraction(input_image)
    
    classified_pieces = get_classified_pieces(pieces_borders)
    
    # בשלב זה נעבוד ללא תמונת רמז (Hint)
    hint_image = None 
    
    # חישוב הסדר והמיקומים
    puzzle_list, width, height, width_px, height_px = order_pieces(
        classified_pieces, pieces_borders, hint_image, puzzle_pieces
    )

    # החזרת רשימת הקואורדינטות והחלקים לשרת
    return puzzle_list