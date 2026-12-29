"""pixels.c for the pixel processors of spp_graph. `library` is None where it was not built: numpy does it then."""
import ctypes
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import spp_strokes
from spp_stack import THREADS

VERSION, FIELDS = 2, 8  # as in pixels.c
LOOP, MOST_LOOPS = 11, 4096
MOST_REGISTERS = 1 << 15  # of 1 KB, for each thread
NAMES = """MOVE SELECT FADD FSUB FMUL FDIV FMOD FMIN FMAX FPOW FATAN FNEG FABS FFLOOR FCEIL FCOS FSIN PCOS PSIN FSQRT FLOG FEXP FEXP2 FLOG2 FMIX
    FEQ FNE FGT FGE FLT FLE IADD ISUB IMUL IDIV IMOD IMIN IMAX INEG IABS IEQ INE IGT IGE ILT ILE BAND BOR BNOT
    TO_INT TO_FLOAT TO_BOOL RANDOM NEAREST SMOOTH ALL STOP AGAIN""".split()
CODES = {name: code for code, name in enumerate(NAMES)}
BOOL, FLOAT, INT = range(3)
UNARY = {0x17: "NEG", 0x23: "ABS", 0x24: "FLOOR", 0x25: "CEIL", 0x28: "SQRT", 0x29: "LOG", 0x2A: "EXP", 0x2B: "EXP2", 0x35: "LOG2"}
BINARY = {0x12: "ADD", 0x13: "SUB", 0x14: "MUL", 0x15: "DIV", 0x16: "MOD", 0x30: "MIN", 0x31: "MAX", 0x36: "POW"}
TESTS = {0x1D: "EQ", 0x1E: "NE", 0x1F: "GT", 0x20: "GE", 0x21: "LT", 0x22: "LE"}


class Program(spp_strokes.Struct):
    _fields_ = spp_strokes.fields("height width channels registers constants count most seed", "code result constant rows columns depths images")


def load():
    library = spp_strokes.library
    try:
        library.pixels_version.restype = library.run_pixels.restype = ctypes.c_int64
        library.run_pixels.argtypes = ctypes.POINTER(Program), ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64
        number, image = ctypes.c_int64, ctypes.c_void_p
        library.warp.restype, library.warp.argtypes = None, (image, image, number, number, number, number, ctypes.c_float, ctypes.c_float, number, number, image, number, number)
        library.average.restype, library.average.argtypes = number, (image, number, number, number, ctypes.c_double, number, number, number, image, number, number)
        return library if library.pixels_version() == VERSION else None
    except AttributeError:  # not built, or an older one
        return None


library = load()


def in_rows(draw, image, step):
    """An image as large as this one: `draw(address of the result, first row, last row)` for `step` rows at a time."""
    result = np.empty(image.shape, np.float32)
    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(lambda first: draw(result[first:].ctypes.data, first, min(first + step, len(image))), range(0, len(image), step)))
    return None if 0 in found else result


def warped(image, by, right, down, repeats):
    image, by = (np.ascontiguousarray(part, np.float32) for part in (image, by))
    height, width, channels = image.shape
    return in_rows(lambda *rows: library.warp(image.ctypes.data, by.ctypes.data, height, width, channels, by.shape[2], right, down, *map(bool, repeats), *rows), image, 64)


def averaged(image, length, rows, columns, wrap):
    """See spp_effects.averaged; None when it cannot be done here."""
    image = np.ascontiguousarray(image, np.float32)
    height, width = image.shape[:2]
    step = max(-(-height // THREADS), 64)
    return in_rows(lambda *part: library.average(image.ctypes.data, height, width, image[0, 0].size, length, rows, columns, wrap, *part), image, step)


class Unknown(Exception):
    """What only numpy does."""


class Writer:
    """Turns a function into instructions for pixels.c. A value is (its type, a register for each component)."""

    def __init__(self, function, plain, slots, inputs):
        """`plain` gives the value of an instruction that is the same for all pixels, `slots` those of the variables before."""
        self.code, self.free, self.fresh, self.uses, self.count = [], [], [], {}, 2  # the first two are the place of the pixel
        self.constants, self.function, self.inputs, self.values = {}, function, inputs, [None] * len(function)
        loops = [(operands[0] + 1, operands[1], operands[2], index) for index, (operation, _, _, operands) in enumerate(function) if operation == LOOP]
        # A variable that a loop sets keeps its registers
        self.slots, self.kept, self.active = {name: self.constant(value) for name, value in slots.items()}, {}, None
        for start, _, _, stop in loops:
            for operation, _, _, operands in function[start:stop]:
                if operation == 7 and operands[1] not in self.kept:
                    width, kind = self.shape(operands[0])
                    kind, registers = self.slots.pop(operands[1], (kind, [self.zero()] * width))  # a 0 has the same bits in every type
                    if len(registers) != width:
                        raise Unknown
                    self.kept[operands[1]] = kind, [self.write("MOVE", register) for register in registers]
        self.uses.update({register: 1 << 30 for _, registers in self.kept.values() for register in registers})
        starts, tests, ends, waiting = {start: (test, end, stop) for start, test, end, stop in loops}, {}, {}, []
        for index, (operation, width, kind, operands) in enumerate(function):
            if index in starts:
                test, end, _ = starts[index]
                outer, self.active = self.active, self.take()
                self.uses[self.active] = 1 << 30
                self.emit("ALL" if outer is None else "MOVE", self.active, outer or 0)
                waiting.append((outer, len(self.code), test, end))
            if operation == 1 and operands[:1] == (8,):
                value = FLOAT, [0, 1]
            else:
                value = plain(function[index]) if operation in (1, 2, 3) else self.translate(operation, width, kind, operands)
            self.values[index] = self.keep(value, kind)
            if waiting and index == waiting[-1][2]:  # the test that ends the loop
                tests[index] = len(self.code)
                self.emit("STOP", self.active, self.active, self.as_bool(self.values[index]))
            while waiting and index == waiting[-1][3]:
                outer, first, test, _ = waiting.pop()
                self.emit("AGAIN", 0, 0, 0, first)
                self.code[tests[test]][7] = len(self.code)
                self.active = outer
            for unused in function.ends[index]:
                self.drop(self.values[unused])
                self.values[unused] = None

    def shape(self, index):
        """(width, type) of a result, before it is computed."""
        _, width, kind, _ = self.function[index]
        return 1 if kind == BOOL else width, kind  # the files give a width of 2 to a truth

    # Registers: numbered from 0, constants from -1 down until the end
    def constant(self, values):
        values = np.asarray(values)
        kind = {"b": BOOL, "f": FLOAT, "i": INT}.get(values.dtype.kind)
        if kind is None or values.size > 4 or values.size != values.shape[-1]:
            raise Unknown
        bits = values.ravel().astype(np.float32 if kind == FLOAT else np.int32).view(np.uint32).tolist()
        return kind, [self.constants.setdefault(each, -1 - len(self.constants)) for each in bits]

    def zero(self):
        return self.constant(np.zeros(1, np.float32))[1][0]

    def take(self):
        if self.free:
            return self.free.pop()
        self.count += 1
        return self.count - 1

    def keep(self, value, kind):
        """A value as the type its instruction says, counted as used."""
        if not isinstance(value, tuple):
            value = self.constant(value)
        value = self.as_type(value, kind)
        for register in value[1]:
            if register > 1:
                self.uses[register] = self.uses.get(register, 0) + 1
        self.free += [register for register in self.fresh if register not in self.uses]
        self.fresh = []
        return value

    def drop(self, value):
        for register in value[1]:
            if register > 1:
                self.uses[register] -= 1
                if not self.uses[register]:
                    del self.uses[register]
                    self.free.append(register)

    def emit(self, name, to, a=0, b=0, c=0):
        self.code.append([CODES[name], *(list(to) + [0] * 4 if isinstance(to, list) else [to, 0, 0, 0])[:4], a, b, c])

    def write(self, name, a=0, b=0, c=0):
        to = self.take()
        self.emit(name, to, a, b, c)
        self.fresh.append(to)
        return to

    def as_type(self, value, kind):
        """numpy's astype"""
        found, registers = value
        if found == kind or not registers:
            return value
        if kind == FLOAT:
            return kind, [self.write("TO_FLOAT", register) for register in registers]
        if found == FLOAT:
            raise Unknown
        return (kind, registers) if kind == INT else (kind, [self.write("TO_BOOL", register) for register in registers])

    def as_bool(self, value):
        kind, registers = value
        if kind == FLOAT:
            return self.write("FNE", registers[0], self.zero())
        return registers[0] if kind == BOOL else self.write("TO_BOOL", registers[0])

    def wide(self, *values):
        """The registers of each value for every component."""
        width = max(len(registers) for _, registers in values)
        if any(len(registers) not in (1, width) for _, registers in values):
            raise Unknown
        return zip(*(registers * (width // len(registers)) for _, registers in values))

    def translate(self, operation, width, kind, operands):
        values = self.values
        if operation is None or operation == LOOP:
            return np.zeros(width, (np.bool_, np.float32, np.int32)[kind])
        if operation == 0:
            return np.asarray(operands)
        if operation == 4:
            if operands[0] in self.kept:
                found, registers = self.kept[operands[0]]
                return found, [self.write("MOVE", register) for register in registers]
            return self.slots.get(operands[0]) or np.zeros(width, np.float32 if kind == FLOAT else np.int32)
        if operation == 7:
            value = values[operands[0]]
            if operands[1] in self.kept:
                found, registers = self.kept[operands[1]]
                if found != value[0] or len(value[1]) != len(registers):
                    raise Unknown
                for to, register in zip(registers, value[1]):
                    self.emit(*(("MOVE", to, register) if self.active is None else ("SELECT", to, self.active, register, to)))
                return value
            before, self.slots[operands[1]] = self.slots.get(operands[1]), self.keep(value, value[0])
            if before and any(register > 1 for register in before[1]):
                self.drop(before)
            return value
        if operation == 9:
            test, yes, no = (values[i] for i in operands)
            if yes[0] != no[0]:
                raise Unknown
            tests = BOOL, [self.as_bool((test[0], [register])) for register in test[1]]
            return yes[0], [self.write("SELECT", *each) for each in self.wide(tests, yes, no)]
        if operation == 12:
            return values[operands[1]]
        if operation in (13, 14, 15):
            if len({values[i][0] for i in operands}) != 1:
                raise Unknown
            return values[operands[0]][0], [register for i in operands for register in values[i][1]]
        if operation == 16:
            found, registers = values[operands[0]]
            chosen = [operands[1] >> 2 * i & 3 for i in range(width)]
            if max(chosen) >= len(registers):
                raise Unknown
            return found, [registers[i] for i in chosen]
        if operation == 0x32:
            shown = self.active
            for test, is_yes in operands[1]:
                test = self.as_bool(values[test])
                test = test if is_yes else self.write("BNOT", test)
                shown = test if shown is None else self.write("BAND", shown, test)
            drawn = self.write("RANDOM", self.constant(np.int32([1]))[1][0] if shown is None else shown)
            return FLOAT, [self.write("FMUL", drawn, register) for register in values[operands[0]][1]]
        if operation in (0x33, 0x34):
            image, (found, at) = self.inputs[operands[1]], values[operands[0]]
            depth = image.shape[2]
            if found != FLOAT or len(at) != 2:
                raise Unknown
            if image.shape[:2] == (1, 1):
                channels = self.constant(np.float32(image[0, 0]))[1]
            else:
                channels = [self.take() for _ in range(depth)]
                self.fresh += channels
                self.emit("SMOOTH" if len(operands) > 2 and operands[2] else "NEAREST", channels, *at, operands[1])
            if operation == 0x34 and depth == 1:  # gray read as a color
                channels = [channels[0]] * 3 + self.constant(np.float32([1]))[1]
            return FLOAT, channels[:width] if image.shape[:2] == (1, 1) else channels
        parts = [values[i] for i in operands]
        found = parts[0][0]
        if any(part[0] != found for part in parts):
            raise Unknown
        if operation == 0x11:
            return (INT, [self.write("TO_INT", register) for register in parts[0][1]]) if found == FLOAT else (FLOAT, [self.write("TO_FLOAT", register) for register in parts[0][1]])
        if operation in (0x1A, 0x1B, 0x1C) and found == BOOL:
            return BOOL, [self.write({0x1A: "BAND", 0x1B: "BOR", 0x1C: "BNOT"}[operation], *each) for each in self.wide(*parts)]
        if operation in TESTS and found != BOOL:
            return BOOL, [self.write("BFI"[found] + TESTS[operation], *each) for each in self.wide(*parts[:2])]
        name = "BFI"[found] + {**UNARY, **BINARY}.get(operation, "")
        if name in CODES and found != BOOL:
            return found, [self.write(name, *each) for each in self.wide(*parts[: 1 if operation in UNARY else 2])]
        if found != FLOAT:
            raise Unknown
        if operation in (0x26, 0x27):
            return FLOAT, [self.write("FCOS" if operation == 0x26 else "FSIN", register) for register in parts[0][1]]
        if operation == 0x2D:
            return FLOAT, [self.write("FATAN", parts[0][1][1], parts[0][1][0])]
        if operation == 0x2E and len(parts[0][1]) == len(parts[1][1]) == 1:
            (length,), (angle,) = parts[0][1], parts[1][1]
            return FLOAT, [self.write("FMUL", length, self.write(name, angle)) for name in ("PCOS", "PSIN")]
        if operation == 0x2F:
            return FLOAT, [self.write("FMIX", *each) for each in self.wide(*parts)]
        if operation == 0x18:
            products = [self.write("FMUL", *each) for each in zip(parts[0][1], parts[1][1])]
            total = products[0]
            for product in products[1:]:
                total = self.write("FADD", total, product)
            return FLOAT, [total]
        raise Unknown


def drawn(function, plain, slots, inputs, size, seed):
    """The image that a function gives, or None when only numpy can compute it."""
    inputs = [np.ascontiguousarray(image, np.float32) for image in inputs]
    try:
        writer = Writer(function, plain, slots, inputs)
        result = writer.keep(writer.values[-1], FLOAT)[1]
    except (Unknown, KeyError):
        return None
    count, constants = writer.count, writer.constants
    if count + len(constants) > MOST_REGISTERS:
        return None

    def numbered(registers):
        registers = np.array(registers, np.int32)
        return np.where(registers < 0, count - 1 - registers, registers).astype(np.int32)

    code, result, total = np.ascontiguousarray(numbered(writer.code).reshape(-1, FIELDS)), numbered(result), count + len(constants)
    reads, jumps = np.isin(code[:, 0], (CODES["NEAREST"], CODES["SMOOTH"])), np.isin(code[:, 0], (CODES["STOP"], CODES["AGAIN"]))
    registers = np.concatenate([code[:, 1:7].ravel(), code[~(reads | jumps), 7], result])
    if not registers.size or registers.min() < 0 or registers.max() >= total or (code[:, 1:5] >= count).any() or not 1 <= len(result) <= 4:
        raise ValueError("not a function that pixels.c can run")
    if (code[reads, 7] >= len(inputs)).any() or (code[jumps, 7] > len(code)).any() or any(image.ndim != 3 or not image.size or image.shape[2] > 4 for image in inputs):
        raise ValueError("not a function that pixels.c can run")
    height, width = size
    shapes = np.array([image.shape for image in inputs] or [(0, 0, 0)], np.int64)
    program = Program(height=height, width=width, channels=len(result), registers=total, constants=len(constants), count=len(code), most=MOST_LOOPS, seed=seed & 0xFFFFFFFF, code=code, result=result,
                      constant=np.array(list(constants) or [0], np.uint32), rows=shapes[:, 0].copy(), columns=shapes[:, 1].copy(), depths=shapes[:, 2].copy(), images=np.array([image.ctypes.data for image in inputs] or [0], np.uintp))  # fmt: skip
    image, rows = np.empty((height, width, len(result)), np.float32), max((1 << 15) // width, 1)
    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(lambda first: library.run_pixels(program, image.ctypes.data, first, min(first + rows, height)), range(0, height, rows)))
    if 0 in found:
        raise MemoryError
    return None if -1 in found else image
