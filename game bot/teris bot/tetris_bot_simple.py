"""
俄羅斯方塊 bot：從畫面、試算到按鍵的教學範例。
使用方式 python tetris_bot_simple.py --check 先檢查座標與辨識 NEXT
使用方式 python tetris_bot_simple.py --play 讓 bot 自動玩遊戲
"""

import sys
import time
from time import perf_counter

import pyautogui


# 先用 capture_coordinates.py 量好，再填入自己的螢幕座標。
# 盤面左上與右下內側角座標；棋盤格數為 20 列 x 10 欄。
BOARD_TOP_LEFT = (755, 213)
BOARD_BOTTOM_RIGHT = (1144, 989)
# 框住 NEXT 最上面的一塊，不要包含第二塊。
NEXT_TOP_LEFT = (1259, 317)
NEXT_BOTTOM_RIGHT = (1411, 402)

ROWS, COLS = 20, 10
START_DELAY = 5            # 切回遊戲的時間
SETTLE_DELAY = 0.5         # 等落地和消行動畫；請依畫面調整
RETRY_DELAY = 0.2          # 盤面不一致時，隔多久再拍一次
RETRY_COUNT = 2            # 最多重新拍幾次（不含第一次）
KEY_DELAY = 0.05
EMPTY_MAX_SUM = 140        # 黑色是 (0, 0, 0)；容許截圖有少量雜訊
# Allow for browser shading/gradient; palette colors remain far enough apart to disambiguate.
COLOR_DISTANCE = 80
MIN_COLOR_PIXELS = 10
TOP_ROWS_TO_IGNORE = 4     # 畫面上正在下落的新方塊，不算已落地方塊

# 每種方塊的初始方向。1 代表有方塊，0 代表空白。
SHAPES = {
    "I": [[1, 1, 1, 1]],
    "J": [[1, 0, 0], [1, 1, 1]],
    "L": [[0, 0, 1], [1, 1, 1]],
    "O": [[1, 1], [1, 1]],
    "S": [[0, 1, 1], [1, 1, 0]],
    "T": [[0, 1, 0], [1, 1, 1]],
    "Z": [[1, 1, 0], [0, 1, 1]],
}

# 這是 NEXT 的顏色，盤面上方塊的顏色不一定相同。
COLORS = {
    "I": (0, 221, 242), "J": (0, 106, 254),
    "L": (254, 127, 0), "O": (255, 233, 2),
    "S": (8, 216, 10), "T": (171, 46, 204), "Z": (228, 33, 11),
}

# 初始方向、順時針轉 1、2、3 次之後的左邊界欄號。
# 遊戲可能因轉向、牆或障礙物而產生位移；實際結果仍須檢查。
START_COLS = {
    "I": [3, 5], "J": [3, 4, 3, 3], "L": [3, 4, 3, 3],
    "O": [4], "S": [3, 4], "T": [3, 4, 3, 3], "Z": [3, 4],
}


def check_settings():
    """座標未填好時停止，避免對錯誤的位置取樣。"""
    points = (BOARD_TOP_LEFT, BOARD_BOTTOM_RIGHT, NEXT_TOP_LEFT, NEXT_BOTTOM_RIGHT)
    if any(p is None for p in points):
        raise ValueError("請先在程式開頭填好盤面與 NEXT 的四個座標。")
    if (BOARD_BOTTOM_RIGHT[0] <= BOARD_TOP_LEFT[0]
            or BOARD_BOTTOM_RIGHT[1] <= BOARD_TOP_LEFT[1]):
        raise ValueError("盤面右下角必須在左上角的右下方。")
    cell_width = (BOARD_BOTTOM_RIGHT[0] - BOARD_TOP_LEFT[0]) / COLS
    cell_height = (BOARD_BOTTOM_RIGHT[1] - BOARD_TOP_LEFT[1]) / ROWS
    if abs(cell_width - cell_height) > max(2, cell_width * 0.05):
        raise ValueError("盤面寬高比例不像 10x20 格，請重新量測左上與右下角。")
    if (NEXT_BOTTOM_RIGHT[0] <= NEXT_TOP_LEFT[0]
            or NEXT_BOTTOM_RIGHT[1] <= NEXT_TOP_LEFT[1]):
        raise ValueError("NEXT 矩形的座標不正確。")
    if len(NEXT_ROIS) != 3:
        raise ValueError("請為三個預告方塊各設定一個 NEXT_ROIS 區域。")
    for top_left, bottom_right in NEXT_ROIS:
        if bottom_right[0] <= top_left[0] or bottom_right[1] <= top_left[1]:
            raise ValueError("NEXT_ROIS 中有無效的矩形座標。")


def cell_center(row, col):
    """第 row 列、第 col 欄的中心點，列和欄都從 0 開始。"""
    cell_width = (BOARD_BOTTOM_RIGHT[0] - BOARD_TOP_LEFT[0]) / COLS
    cell_height = (BOARD_BOTTOM_RIGHT[1] - BOARD_TOP_LEFT[1]) / ROWS
    x = BOARD_TOP_LEFT[0] + (col + 0.5) * cell_width
    y = BOARD_TOP_LEFT[1] + (row + 0.5) * cell_height
    return round(x), round(y)


def read_board(image):
    """每格取 3x3 個內部像素，以多數決降低網格線與落點影子的誤判。"""
    board = []
    cell_width = (BOARD_BOTTOM_RIGHT[0] - BOARD_TOP_LEFT[0]) / COLS
    cell_height = (BOARD_BOTTOM_RIGHT[1] - BOARD_TOP_LEFT[1]) / ROWS
    offsets = (-0.22, 0, 0.22)
    for row in range(ROWS):
        line = []
        for col in range(COLS):
            occupied_votes = 0
            for dy in offsets:
                for dx in offsets:
                    x = round(BOARD_TOP_LEFT[0] + (col + 0.5 + dx) * cell_width)
                    y = round(BOARD_TOP_LEFT[1] + (row + 0.5 + dy) * cell_height)
                    rgb = image.getpixel((x, y))[:3]
                    occupied_votes += sum(rgb) > EMPTY_MAX_SUM
            line.append(1 if occupied_votes >= 5 else 0)
        board.append(line)
    return board


def read_next(image):
    """掃描 NEXT 第一塊的矩形，票數最多的顏色代表方塊種類。"""
    votes = {name: 0 for name in COLORS}
    for y in range(NEXT_TOP_LEFT[1], NEXT_BOTTOM_RIGHT[1], 2):
        for x in range(NEXT_TOP_LEFT[0], NEXT_BOTTOM_RIGHT[0], 2):
            rgb = image.getpixel((x, y))[:3]
            for name, color in COLORS.items():
                distance = sum((rgb[i] - color[i]) ** 2 for i in range(3))
                if distance <= COLOR_DISTANCE ** 2:
                    votes[name] += 1
                    break
    winner = max(votes, key=votes.get)
    if votes[winner] < MIN_COLOR_PIXELS:
        return None, votes
    return winner, votes


def rotate(shape):
    """順時針旋轉 90 度。"""
    return [list(row) for row in zip(*shape[::-1])]


def rotations(shape):
    """依轉動次數列出不重複的形狀。"""
    result = []
    while shape not in result:
        result.append(shape)
        shape = rotate(shape)
    return result


PIECE_ROTATIONS = {piece: rotations(shape) for piece, shape in SHAPES.items()}
PIECE_MASK_ROTATIONS = {
    piece: [
        (len(shape), len(shape[0]), tuple(
            sum(1 << col for col, filled in enumerate(line) if filled)
            for line in shape
        ))
        for shape in orientations
    ]
    for piece, orientations in PIECE_ROTATIONS.items()
}


def fits(board, shape, row, col):
    """這個位置會不會出界或碰到已落地的方塊？"""
    for r in range(len(shape)):
        for c in range(len(shape[0])):
            if shape[r][c]:
                y, x = row + r, col + c
                if y < 0 or y >= ROWS or x < 0 or x >= COLS or board[y][x]:
                    return False
    return True


def drop_row(board, shape, col):
    """從頂端一直往下試，回傳最後停住的列；放不下則回傳 None。"""
    if not fits(board, shape, 0, col):
        return None
    row = 0
    while fits(board, shape, row + 1, col):
        row += 1
    return row


def place_and_clear(board, shape, row, col):
    """複製盤面、放入方塊、消掉滿行；不修改原盤面。"""
    new_board = [line[:] for line in board]
    for r in range(len(shape)):
        for c in range(len(shape[0])):
            if shape[r][c]:
                new_board[row + r][col + c] = 1
    remaining = [line for line in new_board if 0 in line]
    cleared = ROWS - len(remaining)
    return [[0] * COLS for _ in range(cleared)] + remaining, cleared


def get_board_metrics(board):
    """計算盤面的各項特徵：總高度、洞數、凹凸不平度。"""
    heights = [0] * COLS
    covered = [False] * COLS
    holes = 0
    for row, line in enumerate(board):
        for col, occupied in enumerate(line):
            if occupied:
                if not covered[col]:
                    heights[col] = ROWS - row
                    covered[col] = True
            elif covered[col]:
                holes += 1

    aggregate_height = sum(heights)

    # 計算凹凸不平度（相鄰欄高差）
    bumpiness = 0
    for col in range(COLS - 1):
        bumpiness += abs(heights[col] - heights[col + 1])

    return aggregate_height, holes, bumpiness


# 支援多步預判（3個預告方塊）的 ROI 範圍與間距設定
# 請根據您的遊戲畫面調整：若 3 個預告是垂直排列，可設定 box height 或各個方塊的頂點
# Configure each preview piece with its own ((left, top), (right, bottom)) ROI.
# Tune these three rectangles independently if the color vote is zero or incorrect.
NEXT_ROIS = [
    ((1259, 317), (1411, 402)),
    ((1264, 421), (1402, 505)),
    ((1260, 518), (1412, 606)),
]
BEAM_WIDTH = 5
SEARCH_DEPTH = 4  # active piece plus up to three preview pieces


def classify_color(rgb):
    """Return the closest known piece color, or None when it is outside tolerance."""
    best_piece, best_distance = None, None
    for piece, color in COLORS.items():
        distance = sum((rgb[i] - color[i]) ** 2 for i in range(3))
        if best_distance is None or distance < best_distance:
            best_piece, best_distance = piece, distance
    return best_piece if best_distance <= COLOR_DISTANCE ** 2 else None


def read_piece_roi(image, roi):
    """Vote on colors in one preview ROI. Unknown regions return None, never a guess."""
    (x1, y1), (x2, y2) = roi
    votes = {piece: 0 for piece in COLORS}
    for y in range(y1, y2, 2):
        for x in range(x1, x2, 2):
            piece = classify_color(image.getpixel((x, y))[:3])
            if piece is not None:
                votes[piece] += 1
    winner = max(votes, key=votes.get)
    return (winner if votes[winner] >= MIN_COLOR_PIXELS else None), votes


def read_next_3(image):
    """Read and print the three individually configurable preview ROIs."""
    pieces = []
    for index, roi in enumerate(NEXT_ROIS, 1):
        piece, votes = read_piece_roi(image, roi)
        pieces.append(piece)
        print(f"Preview {index} ROI={roi}: {piece}; color votes={votes}", flush=True)
    return pieces


def read_current_piece(image):
    """Identify the active tetromino from its four-cell shape, preferring RGB color.

    Board blocks may use colors different from the preview palette, so if color-based
    matching fails this falls back to the uppermost four-cell shape in the occupancy map.
    Returns (piece_name, {(row, col), ...}); returns (None, set()) if uncertain.
    """
    colored_cells = {piece: set() for piece in COLORS}
    for row in range(ROWS):
        for col in range(COLS):
            piece = classify_color(image.getpixel(cell_center(row, col))[:3])
            if piece is not None:
                colored_cells[piece].add((row, col))

    candidates = []

    def find_shapes(grid_by_piece):
        for piece, occupied_cells in grid_by_piece.items():
            for shape in rotations(SHAPES[piece]):
                height, width = len(shape), len(shape[0])
                for top in range(ROWS - height + 1):
                    for left in range(COLS - width + 1):
                        cells = {
                            (top + row, left + col)
                            for row, line in enumerate(shape)
                            for col, filled in enumerate(line)
                            if filled
                        }
                        if cells <= occupied_cells:
                            candidates.append((top, piece, cells))

    # Prefer color+shape matching. This also works when the board palette differs from NEXT.
    find_shapes(colored_cells)
    if not candidates:
        # Color-independent fallback scans the entire occupancy grid, not only its top rows.
        occupancy = read_board(image)
        occupied = {
            (row, col)
            for row in range(ROWS)
            for col in range(COLS)
            if occupancy[row][col]
        }
        find_shapes({piece: occupied for piece in SHAPES})
    if not candidates:
        return None, set()
    _, piece, cells = min(candidates, key=lambda item: item[0])
    return piece, cells


def score_after_move(board, cleared):
    """Reward line clears; penalize holes, aggregate height, and surface roughness."""
    aggregate_height, holes, bumpiness = get_board_metrics(board)
    clear_reward = 450 * cleared + 150 * cleared * cleared
    return clear_reward - 1000 * holes - 8 * aggregate_height - 6 * bumpiness


def get_all_moves(board, piece):
    """Enumerate all legal rotations and horizontal positions for one piece."""
    moves = []
    for turns, shape in enumerate(PIECE_ROTATIONS[piece]):
        for col in range(COLS - len(shape[0]) + 1):
            row = drop_row(board, shape, col)
            if row is None:
                continue
            after, cleared = place_and_clear(board, shape, row, col)
            moves.append({
                "score": score_after_move(after, cleared),
                "turns": turns,
                "col": col,
                "row": row,
                "board": after,
            })
    return moves


def choose_move_beam_search(board, pieces, beam_width=BEAM_WIDTH):
    """Bit-mask Beam Search; return the first move of the highest-scoring path."""
    pieces = list(pieces[:SEARCH_DEPTH])
    if not pieces or any(piece not in SHAPES for piece in pieces):
        return None

    full_row = (1 << COLS) - 1
    initial_rows = tuple(
        sum(1 << col for col, cell in enumerate(line) if cell)
        for line in board
    )

    def score_rows(rows, cleared):
        heights = []
        holes = 0
        for col in range(COLS):
            column_bits = 0
            bit = 1 << col
            for row, row_bits in enumerate(rows):
                if row_bits & bit:
                    column_bits |= 1 << (ROWS - row - 1)
            height = column_bits.bit_length()
            heights.append(height)
            holes += height - column_bits.bit_count()
        bumpiness = sum(abs(heights[col] - heights[col + 1]) for col in range(COLS - 1))
        return 450 * cleared + 150 * cleared * cleared - 1000 * holes - 8 * sum(heights) - 6 * bumpiness

    def mask_moves(rows, piece):
        moves = []
        for turns, (shape_height, shape_width, shape_rows) in enumerate(PIECE_MASK_ROTATIONS[piece]):
            for col in range(COLS - shape_width + 1):
                shifted = tuple(mask << col for mask in shape_rows)

                def fits_at(top):
                    return all(not (rows[top + offset] & mask) for offset, mask in enumerate(shifted))

                if not fits_at(0):
                    continue
                top = 0
                while top + shape_height < ROWS and fits_at(top + 1):
                    top += 1
                placed = list(rows)
                for offset, mask in enumerate(shifted):
                    placed[top + offset] |= mask
                cleared = sum(row_bits == full_row for row_bits in placed)
                if cleared:
                    placed = [0] * cleared + [row_bits for row_bits in placed if row_bits != full_row]
                placed_rows = tuple(placed)
                moves.append((score_rows(placed_rows, cleared), turns, col, top, placed_rows))
        return moves

    first_moves = mask_moves(initial_rows, pieces[0])
    if not first_moves:
        return None

    beam = [
        {"total": move[0], "board": move[4], "first": move}
        for move in first_moves
    ]
    beam.sort(key=lambda node: node["total"], reverse=True)
    beam = beam[:beam_width]

    for piece in pieces[1:]:
        expanded = []
        for node in beam:
            for move in mask_moves(node["board"], piece):
                expanded.append({
                    "total": node["total"] + move[0],
                    "board": move[4],
                    "first": node["first"],
                })
        if not expanded:
            break
        expanded.sort(key=lambda node: node["total"], reverse=True)
        beam = expanded[:beam_width]

    best = max(beam, key=lambda node: node["total"])
    first = best["first"]
    first_board = [[(row_bits >> col) & 1 for col in range(COLS)] for row_bits in first[4]]
    return best["total"], first[1], first[2], first[3], first_board


def choose_move(board, piece, preview_pieces=None):
    """Keep the legacy return shape while searching active piece plus known previews."""
    sequence = [piece] + list(preview_pieces or [])
    return choose_move_beam_search(board, sequence, BEAM_WIDTH)


def send_move(piece, turns, col):
    """先轉、再水平移動、最後按空白鍵直接落下。"""
    for _ in range(turns):
        pyautogui.press("up")
        time.sleep(KEY_DELAY)
    distance = col - START_COLS[piece][turns]
    for _ in range(abs(distance)):
        pyautogui.press("right" if distance > 0 else "left")
        time.sleep(KEY_DELAY)
    pyautogui.press("space")


def show_board(board):
    print("   0123456789")
    for row, line in enumerate(board):
        print(f"{row:2} " + "".join("#" if cell else "." for cell in line))


def check_board(expected):
    """核對試算盤面；暫時不一致時重拍，回傳（是否一致, 最後的畫面盤面）。"""
    for attempt in range(RETRY_COUNT + 1):
        actual = read_board(pyautogui.screenshot())
        if actual[TOP_ROWS_TO_IGNORE:] == expected[TOP_ROWS_TO_IGNORE:]:
            if attempt > 0:
                print(f"重新檢查第 {attempt} 次後，盤面一致，繼續。")
            return True, actual
        if attempt < RETRY_COUNT:
            print(f"盤面暫時不一致，等待 {RETRY_DELAY} 秒後重新檢查。")
            time.sleep(RETRY_DELAY)
    return False, actual


def countdown():
    print(f"{START_DELAY} 秒後讀取畫面，請切回遊戲並確認遊戲有鍵盤焦點。")
    time.sleep(START_DELAY)


def inspect_screen():
    """Print the board, detected active piece, and all three preview detections."""
    check_settings()
    countdown()
    image = pyautogui.screenshot()
    show_board(read_board(image))
    current, active_cells = read_current_piece(image)
    print(f"Active piece: {current}; cells: {sorted(active_cells)}")
    preview = read_next_3(image)
    print(f"Piece sequence: {[current] + preview}")


def play():
    """Read each live screen, search active + three preview pieces, and play one move."""
    check_settings()
    countdown()
    while True:
        current, active_cells, preview = None, set(), [None, None, None]
        image = None
        previous_signature = None
        stable_state = False
        for attempt in range(5):
            image = pyautogui.screenshot()
            current, active_cells = read_current_piece(image)
            preview = read_next_3(image)
            if current is not None and preview[0] is not None:
                signature = (current, preview[0], preview[1])
                if signature == previous_signature:
                    stable_state = True
                    break
                previous_signature = signature
            if attempt < 4:
                print("Waiting briefly for the active piece and preview queue to stabilize.")
                time.sleep(0.12)

        if current is None:
            print("Could not identify the active piece. Check board coordinates and color palette.")
            print(
                f"Screenshot={image.size}; board corners="
                f"{BOARD_TOP_LEFT} to {BOARD_BOTTOM_RIGHT}; sampled occupancy:"
            )
            show_board(read_board(image))
            return

        if preview[0] is None:
            print("Could not identify the next piece. Adjust NEXT_ROIS; stopping without guessing.")
            return
        if not stable_state:
            print("Preview did not fully stabilize; using the latest readable frame.")
        if preview[1] is None:
            print("Second preview is not recognized; using the current piece and first preview only.")
            preview = preview[:1]
        elif preview[2] is None:
            print("Third preview is not recognized; continuing with the current piece and first two previews.")
            preview = preview[:2]

        board = read_board(image)
        # The screenshot includes the falling piece; remove those four cells before simulation.
        for row, col in active_cells:
            board[row][col] = 0

        started = perf_counter()
        move = choose_move(board, current, preview)
        search_ms = (perf_counter() - started) * 1000
        if move is None:
            print("No legal placement found; stopping.")
            return

        score, turns, col, row, expected = move
        direction = "no rotation" if turns == 0 else f"rotate clockwise {turns} time(s)"
        print(
            f"Sequence {[current] + preview}; first move: {direction}, col={col}, "
            f"row={row}, path score={score:.1f}, search={search_ms:.2f} ms",
            flush=True,
        )
        send_move(current, turns, col)
        # Hard drop locks the piece and creates the next active piece; next loop re-reads screen.
        time.sleep(SETTLE_DELAY)


def demo():
    """不讀取螢幕、不按鍵，示範在一個盤面試放 T。"""
    board = [[0] * COLS for _ in range(ROWS)]
    board[-1] = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    print("試算前：")
    show_board(board)
    score, turns, col, row, after = choose_move(board, "T", [])
    print(f"T：轉 {turns} 次，放第 {col} 欄、第 {row} 列，評分 {score}")
    print("試算後：")
    show_board(after)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            demo()
        elif sys.argv[1:] == ["--check"]:
            check_settings()
            inspect_screen()
        elif sys.argv[1:] == ["--play"]:
            check_settings()
            play()
        else:
            print("用法：不加參數試算，或使用 --check / --play")
    except (pyautogui.FailSafeException, KeyboardInterrupt):
        print("\n已停止。")
    except ValueError as error:
        print(f"設定有誤：{error}")
