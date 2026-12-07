#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace bench_io {

struct CsrMatrix {
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t nnz = 0;
    std::vector<int32_t> row_offsets;
    std::vector<int32_t> column_indices;
    std::vector<double> values;
};

struct BsrMatrix {
    uint64_t block_rows = 0;
    uint64_t block_cols = 0;
    uint64_t block_nnz = 0;
    uint32_t block_size = 1;
    std::vector<uint64_t> row_offsets;
    std::vector<uint64_t> column_indices;
    std::vector<uint64_t> diagonal_positions;
    std::vector<double> values;  // row-major within each block_size x block_size block
};

struct MatrixProfile {
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t nnz = 0;
    bool has_zero_diagonal = false;
    int32_t missing_diagonal_rows = 0;
    bool is_numerically_symmetric = false;
    bool all_diag_positive = false;
    bool is_spd_candidate = false;
    int32_t max_row_nnz = 0;
    double median_row_nnz = 0.0;
};

namespace detail {

inline bool is_little_endian() {
    const uint16_t v = 1;
    return *reinterpret_cast<const unsigned char*>(&v) == 1;
}

inline uint64_t read_be_uint(const unsigned char* p, unsigned width) {
    if (width == 4) {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return is_little_endian() ? __builtin_bswap32(v) : v;
    }
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return is_little_endian() ? __builtin_bswap64(v) : v;
}

inline double read_be_double(const unsigned char* p) {
    uint64_t u = read_be_uint(p, 8);
    double d = 0.0;
    std::memcpy(&d, &u, sizeof(d));
    return d;
}

struct FdGuard {
    int fd = -1;
    uint64_t size = 0;
    explicit FdGuard(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("cannot open file '" + path + "': " + std::strerror(errno));
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("cannot stat file '" + path + "'");
        }
        size = static_cast<uint64_t>(st.st_size);
    }
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

inline void pread_exact(int fd, void* dst, size_t n, uint64_t offset) {
    auto* ptr = static_cast<unsigned char*>(dst);
    size_t remaining = n;
    uint64_t pos = offset;
    while (remaining > 0) {
        const size_t chunk = std::min<size_t>(remaining, 8u << 20);
        const ssize_t got = ::pread(fd, ptr, chunk, static_cast<off_t>(pos));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            throw std::runtime_error("unexpected EOF or read error in binary input");
        }
        ptr += got;
        remaining -= static_cast<size_t>(got);
        pos += static_cast<uint64_t>(got);
    }
}

inline unsigned detect_petsc_int_width(int fd, uint64_t file_size, uint64_t offset, uint64_t class_id) {
    if (offset > file_size || file_size - offset < 8) {
        throw std::runtime_error("PETSc binary file too small for header");
    }
    unsigned char hdr[8]{};
    pread_exact(fd, hdr, sizeof(hdr), offset);
    if (read_be_uint(hdr, 4) == class_id) return 4;
    if (read_be_uint(hdr, 8) == class_id) return 8;
    throw std::runtime_error("invalid PETSc binary class id");
}

inline std::string to_lower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

inline const char* skip_ws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    return p;
}

inline bool is_blank_or_comment(const std::string& line) {
    for (char ch : line) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        return ch == '%';
    }
    return true;
}

struct ColVal {
    int32_t col;
    double val;
};

inline void finalize_unsorted_rows(int32_t rows, int32_t cols,
                                   std::vector<int32_t>& row_offsets,
                                   std::vector<int32_t>& col_indices,
                                   std::vector<double>& values,
                                   CsrMatrix& out) {
    out.rows = rows;
    out.cols = cols;
    std::vector<int32_t> merged_counts(static_cast<size_t>(rows), 0);

    #pragma omp parallel for schedule(dynamic, 256)
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t start = row_offsets[r];
        const int32_t end = row_offsets[r + 1];
        const int32_t len = end - start;
        if (len <= 0) {
            merged_counts[r] = 0;
            continue;
        }
        if (len == 1) {
            merged_counts[r] = 1;
            continue;
        }
        std::vector<ColVal> tmp(static_cast<size_t>(len));
        for (int32_t k = 0; k < len; ++k) {
            tmp[k] = {col_indices[start + k], values[start + k]};
        }
        std::sort(tmp.begin(), tmp.end(), [](const ColVal& a, const ColVal& b) {
            return a.col < b.col;
        });
        int32_t write = 0;
        for (int32_t k = 0; k < len; ++k) {
            if (write > 0 && tmp[write - 1].col == tmp[k].col) {
                tmp[write - 1].val += tmp[k].val;
            } else {
                tmp[write++] = tmp[k];
            }
        }
        for (int32_t k = 0; k < write; ++k) {
            col_indices[start + k] = tmp[k].col;
            values[start + k] = tmp[k].val;
        }
        merged_counts[r] = write;
    }

    bool needs_compact = false;
    uint64_t total_nnz = 0;
    for (int32_t r = 0; r < rows; ++r) {
        if (merged_counts[r] != row_offsets[r + 1] - row_offsets[r]) {
            needs_compact = true;
        }
        total_nnz += static_cast<uint64_t>(merged_counts[r]);
    }
    if (total_nnz > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("matrix nnz exceeds int32 limit");
    }
    out.nnz = static_cast<int32_t>(total_nnz);
    if (!needs_compact) {
        out.row_offsets = std::move(row_offsets);
        out.column_indices = std::move(col_indices);
        out.values = std::move(values);
        return;
    }

    out.row_offsets.assign(static_cast<size_t>(rows) + 1, 0);
    for (int32_t r = 0; r < rows; ++r) {
        out.row_offsets[r + 1] = out.row_offsets[r] + merged_counts[r];
    }
    out.column_indices.resize(total_nnz);
    out.values.resize(total_nnz);
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t src = row_offsets[r];
        const int32_t dst = out.row_offsets[r];
        const int32_t len = merged_counts[r];
        for (int32_t k = 0; k < len; ++k) {
            out.column_indices[dst + k] = col_indices[src + k];
            out.values[dst + k] = values[src + k];
        }
    }
}

}  // namespace detail

inline std::string detect_format(const std::string& path, const std::string& requested) {
    const std::string req = detail::to_lower(requested);
    if (req == "mtx" || req == "petsc") return req;
    if (req != "auto" && !req.empty()) {
        throw std::runtime_error("unsupported format option: " + requested);
    }

    detail::FdGuard file(path);
    if (file.size >= 8) {
        unsigned char hdr[8]{};
        detail::pread_exact(file.fd, hdr, sizeof(hdr), 0);
        const uint64_t id32 = detail::read_be_uint(hdr, 4);
        const uint64_t id64 = detail::read_be_uint(hdr, 8);
        if (id32 == 1211216u || id64 == 1211216u || id32 == 1211214u || id64 == 1211214u) {
            return "petsc";
        }
        if (std::memcmp(hdr, "%%Matrix", 8) == 0) {
            return "mtx";
        }
    }
    const std::string low = detail::to_lower(path);
    if (low.size() >= 4 && low.compare(low.size() - 4, 4, ".mtx") == 0) {
        return "mtx";
    }
    throw std::runtime_error("unable to detect input format for '" + path + "'; pass --format mtx|petsc");
}

inline CsrMatrix load_mtx_matrix(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open MatrixMarket file '" + path + "'");
    }

    std::string header;
    if (!std::getline(in, header)) {
        throw std::runtime_error("empty MatrixMarket file '" + path + "'");
    }
    if (header.rfind("%%MatrixMarket", 0) != 0) {
        throw std::runtime_error("missing %%MatrixMarket header in '" + path + "'");
    }

    std::string mm_tag, object, format, field, symmetry;
    {
        std::istringstream hs(header);
        hs >> mm_tag >> object >> format >> field >> symmetry;
    }
    object = detail::to_lower(object);
    format = detail::to_lower(format);
    field = detail::to_lower(field);
    symmetry = detail::to_lower(symmetry);
    if (field.empty()) field = "real";
    if (symmetry.empty()) symmetry = "general";

    if (object != "matrix" || format != "coordinate") {
        throw std::runtime_error("MatrixMarket input must be 'matrix coordinate' (got '" +
                                 object + " " + format + "')");
    }
    if (field != "real" && field != "integer" && field != "pattern") {
        throw std::runtime_error("unsupported MatrixMarket field '" + field +
                                 "' (only real/integer/pattern are supported)");
    }
    if (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric") {
        throw std::runtime_error("unsupported MatrixMarket symmetry '" + symmetry + "'");
    }
    const bool is_pattern = (field == "pattern");
    const bool is_sym = (symmetry == "symmetric");
    const bool is_skew = (symmetry == "skew-symmetric");

    std::string line;
    int64_t nrows64 = 0, ncols64 = 0, nnz_lines64 = 0;
    bool got_dims = false;
    while (std::getline(in, line)) {
        if (detail::is_blank_or_comment(line)) continue;
        std::istringstream ds(line);
        if (!(ds >> nrows64 >> ncols64 >> nnz_lines64)) {
            throw std::runtime_error("invalid MatrixMarket dimension line in '" + path + "'");
        }
        got_dims = true;
        break;
    }
    if (!got_dims || nrows64 <= 0 || ncols64 <= 0 || nnz_lines64 < 0) {
        throw std::runtime_error("invalid MatrixMarket dimensions in '" + path + "'");
    }
    if (nrows64 != ncols64) {
        throw std::runtime_error("matrix must be square");
    }
    if (nrows64 > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("matrix dimension exceeds int32 limit");
    }

    const int32_t n = static_cast<int32_t>(nrows64);
    const uint64_t max_entries = (is_sym || is_skew)
        ? static_cast<uint64_t>(nnz_lines64) * 2u
        : static_cast<uint64_t>(nnz_lines64);
    if (max_entries > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("expanded matrix nnz exceeds int32 limit");
    }

    struct Triplet {
        int32_t r;
        int32_t c;
        double v;
    };
    std::vector<Triplet> entries;
    entries.reserve(static_cast<size_t>(max_entries));
    std::vector<int32_t> counts(static_cast<size_t>(n), 0);

    int64_t read_lines = 0;
    while (read_lines < nnz_lines64 && std::getline(in, line)) {
        if (detail::is_blank_or_comment(line)) continue;
        const char* p = detail::skip_ws(line.c_str());
        char* end1 = nullptr;
        errno = 0;
        const long long r1 = std::strtoll(p, &end1, 10);
        if (errno != 0 || end1 == p) {
            throw std::runtime_error("malformed MatrixMarket row index");
        }
        p = detail::skip_ws(end1);
        char* end2 = nullptr;
        errno = 0;
        const long long c1 = std::strtoll(p, &end2, 10);
        if (errno != 0 || end2 == p) {
            throw std::runtime_error("malformed MatrixMarket column index");
        }
        if (r1 < 1 || r1 > nrows64 || c1 < 1 || c1 > ncols64) {
            throw std::runtime_error("MatrixMarket index out of bounds");
        }
        double val = 1.0;
        if (!is_pattern) {
            p = detail::skip_ws(end2);
            char* end3 = nullptr;
            errno = 0;
            val = std::strtod(p, &end3);
            if (errno == ERANGE || end3 == p || !std::isfinite(val)) {
                if (end3 == p || !std::isfinite(val)) {
                    throw std::runtime_error("malformed or non-finite MatrixMarket value");
                }
            }
        }
        const int32_t r = static_cast<int32_t>(r1 - 1);
        const int32_t c = static_cast<int32_t>(c1 - 1);
        entries.push_back({r, c, val});
        ++counts[r];
        if ((is_sym || is_skew) && r != c) {
            entries.push_back({c, r, is_skew ? -val : val});
            ++counts[c];
        }
        ++read_lines;
    }
    if (read_lines != nnz_lines64) {
        throw std::runtime_error("unexpected EOF before reading all MatrixMarket entries");
    }

    std::vector<int32_t> row_offsets(static_cast<size_t>(n) + 1, 0);
    for (int32_t r = 0; r < n; ++r) {
        row_offsets[r + 1] = row_offsets[r] + counts[r];
    }
    std::vector<int32_t> cursor = row_offsets;
    std::vector<int32_t> col_indices(entries.size());
    std::vector<double> values(entries.size());
    for (const auto& t : entries) {
        const int32_t dst = cursor[t.r]++;
        col_indices[dst] = t.c;
        values[dst] = t.v;
    }
    entries.clear();
    entries.shrink_to_fit();

    CsrMatrix out;
    detail::finalize_unsorted_rows(n, n, row_offsets, col_indices, values, out);
    return out;
}

inline CsrMatrix load_petsc_matrix(const std::string& path) {
    detail::FdGuard file(path);
    const unsigned w = detail::detect_petsc_int_width(file.fd, file.size, 0, 1211216u);
    unsigned char hdr[32]{};
    detail::pread_exact(file.fd, hdr, 4 * w, 0);
    const uint64_t rows64 = detail::read_be_uint(hdr + w, w);
    const uint64_t cols64 = detail::read_be_uint(hdr + 2 * w, w);
    const uint64_t nnz64 = detail::read_be_uint(hdr + 3 * w, w);

    if (rows64 == 0 || rows64 != cols64) {
        throw std::runtime_error("PETSc matrix must be non-empty and square");
    }
    if (rows64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        nnz64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("PETSc matrix rows or nnz exceeds int32 CSR limit");
    }

    const uint64_t base_bytes = (4 + rows64 + nnz64) * w;
    const uint64_t real_bytes = base_bytes + nnz64 * 8;
    const uint64_t complex_bytes = base_bytes + nnz64 * 16;
    if (file.size == complex_bytes && nnz64 > 0) {
        throw std::runtime_error("complex PETSc matrices are not supported in FP64 suite");
    }
    if (file.size != real_bytes) {
        throw std::runtime_error("PETSc matrix file size mismatch");
    }

    std::vector<unsigned char> raw(static_cast<size_t>(file.size));
    detail::pread_exact(file.fd, raw.data(), raw.size(), 0);

    const int32_t n = static_cast<int32_t>(rows64);
    const int32_t nnz = static_cast<int32_t>(nnz64);
    std::vector<int32_t> row_offsets(static_cast<size_t>(n) + 1, 0);
    for (int32_t r = 0; r < n; ++r) {
        const uint64_t cnt = detail::read_be_uint(raw.data() + (4 + static_cast<uint64_t>(r)) * w, w);
        if (cnt > static_cast<uint64_t>(nnz - row_offsets[r])) {
            throw std::runtime_error("invalid PETSc row count");
        }
        row_offsets[r + 1] = row_offsets[r] + static_cast<int32_t>(cnt);
    }
    if (row_offsets.back() != nnz) {
        throw std::runtime_error("PETSc row counts do not sum to nnz");
    }

    const unsigned char* col_bytes = raw.data() + (4 + rows64) * w;
    const unsigned char* val_bytes = raw.data() + base_bytes;
    std::vector<int32_t> col_indices(static_cast<size_t>(nnz));
    std::vector<double> values(static_cast<size_t>(nnz));

    bool bad = false;
    #pragma omp parallel for schedule(static) reduction(|| : bad)
    for (int32_t k = 0; k < nnz; ++k) {
        const uint64_t col = detail::read_be_uint(col_bytes + static_cast<uint64_t>(k) * w, w);
        const double val = detail::read_be_double(val_bytes + static_cast<uint64_t>(k) * 8);
        if (col >= rows64 || !std::isfinite(val)) {
            bad = true;
        }
        col_indices[k] = static_cast<int32_t>(col);
        values[k] = val;
    }
    if (bad) {
        throw std::runtime_error("out-of-range column index or non-finite value in PETSc matrix");
    }

    CsrMatrix out;
    detail::finalize_unsorted_rows(n, n, row_offsets, col_indices, values, out);
    return out;
}

inline CsrMatrix load_matrix(const std::string& path, const std::string& format = "auto") {
    const std::string fmt = detect_format(path, format);
    if (fmt == "mtx") return load_mtx_matrix(path);
    return load_petsc_matrix(path);
}

inline std::vector<double> load_mtx_vector(const std::string& path, int32_t expected_n) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open MatrixMarket vector '" + path + "'");
    std::string header;
    if (!std::getline(in, header) || header.rfind("%%MatrixMarket", 0) != 0) {
        throw std::runtime_error("missing %%MatrixMarket header in vector '" + path + "'");
    }
    std::string mm_tag, object, format, field, symmetry;
    {
        std::istringstream hs(header);
        hs >> mm_tag >> object >> format >> field >> symmetry;
    }
    format = detail::to_lower(format);
    field = detail::to_lower(field);
    if (field != "real" && field != "integer") {
        throw std::runtime_error("unsupported MatrixMarket vector field '" + field + "'");
    }

    std::string line;
    if (format == "array") {
        int64_t rows64 = 0, cols64 = 0;
        bool got_dims = false;
        while (std::getline(in, line)) {
            if (detail::is_blank_or_comment(line)) continue;
            std::istringstream ds(line);
            if (!(ds >> rows64 >> cols64)) {
                throw std::runtime_error("invalid MatrixMarket array vector dimension line");
            }
            got_dims = true;
            break;
        }
        if (!got_dims || !((rows64 == expected_n && cols64 >= 1) || (cols64 == expected_n && rows64 == 1))) {
            throw std::runtime_error("MatrixMarket vector dimension mismatch");
        }
        std::vector<double> vec(static_cast<size_t>(expected_n), 0.0);
        int32_t idx = 0;
        while (idx < expected_n && std::getline(in, line)) {
            if (detail::is_blank_or_comment(line)) continue;
            const char* p = detail::skip_ws(line.c_str());
            char* endp = nullptr;
            const double v = std::strtod(p, &endp);
            if (endp == p || !std::isfinite(v)) {
                throw std::runtime_error("invalid value in MatrixMarket vector");
            }
            vec[idx++] = v;
        }
        if (idx != expected_n) {
            throw std::runtime_error("unexpected EOF reading MatrixMarket vector");
        }
        return vec;
    }
    if (format == "coordinate") {
        int64_t rows64 = 0, cols64 = 0, nnz64 = 0;
        bool got_dims = false;
        while (std::getline(in, line)) {
            if (detail::is_blank_or_comment(line)) continue;
            std::istringstream ds(line);
            if (!(ds >> rows64 >> cols64 >> nnz64)) {
                throw std::runtime_error("invalid MatrixMarket coordinate vector dimension line");
            }
            got_dims = true;
            break;
        }
        if (!got_dims || rows64 != expected_n || cols64 != 1) {
            throw std::runtime_error("MatrixMarket coordinate vector dimension mismatch");
        }
        std::vector<double> vec(static_cast<size_t>(expected_n), 0.0);
        int64_t read_lines = 0;
        while (read_lines < nnz64 && std::getline(in, line)) {
            if (detail::is_blank_or_comment(line)) continue;
            std::istringstream es(line);
            int64_t r1 = 0, c1 = 0;
            double v = 0.0;
            if (!(es >> r1 >> c1 >> v) || r1 < 1 || r1 > expected_n || c1 != 1 || !std::isfinite(v)) {
                throw std::runtime_error("invalid entry in MatrixMarket coordinate vector");
            }
            vec[r1 - 1] += v;
            ++read_lines;
        }
        if (read_lines != nnz64) {
            throw std::runtime_error("unexpected EOF reading MatrixMarket coordinate vector");
        }
        return vec;
    }
    throw std::runtime_error("unsupported MatrixMarket vector format '" + format + "'");
}

inline std::vector<double> load_petsc_vector(const std::string& path, int32_t expected_n) {
    detail::FdGuard file(path);
    const unsigned w = detail::detect_petsc_int_width(file.fd, file.size, 0, 1211214u);
    unsigned char hdr[16]{};
    detail::pread_exact(file.fd, hdr, 2 * w, 0);
    const uint64_t len = detail::read_be_uint(hdr + w, w);
    if (len != static_cast<uint64_t>(expected_n)) {
        throw std::runtime_error("PETSc vector length mismatch");
    }
    const uint64_t vec_bytes = 2 * w + len * 8;
    if (file.size < vec_bytes) {
        throw std::runtime_error("truncated PETSc vector file");
    }
    std::vector<unsigned char> raw(static_cast<size_t>(len * 8));
    detail::pread_exact(file.fd, raw.data(), raw.size(), 2 * w);
    std::vector<double> out(static_cast<size_t>(expected_n));
    bool bad = false;
    #pragma omp parallel for schedule(static) reduction(|| : bad)
    for (int32_t i = 0; i < expected_n; ++i) {
        const double v = detail::read_be_double(raw.data() + static_cast<uint64_t>(i) * 8);
        if (!std::isfinite(v)) bad = true;
        out[i] = v;
    }
    if (bad) {
        throw std::runtime_error("non-finite value in PETSc vector");
    }
    return out;
}

inline std::vector<double> load_rhs_vector(const std::string& path, int32_t expected_n, const std::string& format = "auto") {
    const std::string fmt = detect_format(path, format);
    if (fmt == "mtx") return load_mtx_vector(path, expected_n);
    return load_petsc_vector(path, expected_n);
}

inline std::vector<double> generate_rhs_A_ones(const CsrMatrix& csr) {
    std::vector<double> rhs(static_cast<size_t>(csr.rows), 0.0);
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < csr.rows; ++r) {
        long double sum = 0.0L;
        for (int32_t k = csr.row_offsets[r]; k < csr.row_offsets[r + 1]; ++k) {
            sum += static_cast<long double>(csr.values[k]);
        }
        rhs[r] = static_cast<double>(sum);
    }
    return rhs;
}

inline MatrixProfile inspect_csr(const CsrMatrix& csr) {
    MatrixProfile p;
    p.rows = csr.rows;
    p.cols = csr.cols;
    p.nnz = csr.nnz;
    if (csr.rows <= 0) return p;

    int32_t missing_diag = 0;
    int32_t zero_diag = 0;
    int32_t non_pos_diag = 0;
    int32_t max_len = 0;
    std::vector<int32_t> lengths(static_cast<size_t>(csr.rows));

    #pragma omp parallel for schedule(static) reduction(+ : missing_diag, zero_diag, non_pos_diag) reduction(max : max_len)
    for (int32_t r = 0; r < csr.rows; ++r) {
        const int32_t begin = csr.row_offsets[r];
        const int32_t end = csr.row_offsets[r + 1];
        const int32_t len = end - begin;
        lengths[r] = len;
        if (len > max_len) max_len = len;

        const auto* c_begin = csr.column_indices.data() + begin;
        const auto* c_end = csr.column_indices.data() + end;
        const auto* it = std::lower_bound(c_begin, c_end, r);
        if (it == c_end || *it != r) {
            ++missing_diag;
            ++non_pos_diag;
        } else {
            const double d = csr.values[begin + (it - c_begin)];
            if (d == 0.0) ++zero_diag;
            if (!(d > 0.0)) ++non_pos_diag;
        }
    }

    p.missing_diagonal_rows = missing_diag;
    p.has_zero_diagonal = (zero_diag > 0);
    p.all_diag_positive = (missing_diag == 0 && non_pos_diag == 0);
    p.max_row_nnz = max_len;

    std::sort(lengths.begin(), lengths.end());
    if (lengths.size() % 2 == 1) {
        p.median_row_nnz = static_cast<double>(lengths[lengths.size() / 2]);
    } else {
        p.median_row_nnz = 0.5 * (lengths[lengths.size() / 2 - 1] + lengths[lengths.size() / 2]);
    }

    bool sym = true;
    #pragma omp parallel for schedule(dynamic, 256) reduction(&& : sym)
    for (int32_t r = 0; r < csr.rows; ++r) {
        if (!sym) continue;
        for (int32_t k = csr.row_offsets[r]; k < csr.row_offsets[r + 1]; ++k) {
            const int32_t c = csr.column_indices[k];
            if (r == c) continue;
            const double v = csr.values[k];
            const int32_t t_begin = csr.row_offsets[c];
            const int32_t t_end = csr.row_offsets[c + 1];
            const auto* c_begin = csr.column_indices.data() + t_begin;
            const auto* c_end = csr.column_indices.data() + t_end;
            const auto* it = std::lower_bound(c_begin, c_end, r);
            if (it == c_end || *it != r) {
                if (std::abs(v) > 1e-12) {
                    sym = false;
                    break;
                }
            } else {
                const double v_t = csr.values[t_begin + (it - c_begin)];
                const double scale = std::max(1.0, std::max(std::abs(v), std::abs(v_t)));
                if (std::abs(v - v_t) > 1e-12 * scale) {
                    sym = false;
                    break;
                }
            }
        }
    }
    p.is_numerically_symmetric = sym;
    p.is_spd_candidate = p.is_numerically_symmetric && p.all_diag_positive && !p.has_zero_diagonal;
    return p;
}

inline BsrMatrix csr_to_bsr(const CsrMatrix& csr, uint32_t block_size) {
    if (block_size < 2 || block_size > 5) {
        throw std::runtime_error("BSR conversion only supports block_size in {2,3,4,5}");
    }
    if (csr.rows <= 0 || csr.rows % static_cast<int32_t>(block_size) != 0) {
        throw std::runtime_error("matrix row count is not divisible by block_size");
    }

    const uint64_t bs = block_size;
    const uint64_t bs2 = bs * bs;
    const uint64_t brows = static_cast<uint64_t>(csr.rows) / bs;

    BsrMatrix bsr;
    bsr.block_rows = brows;
    bsr.block_cols = brows;
    bsr.block_size = block_size;
    bsr.row_offsets.assign(static_cast<size_t>(brows) + 1, 0);
    bsr.diagonal_positions.assign(static_cast<size_t>(brows), 0);

    std::vector<uint64_t> row_block_cols;
    for (uint64_t br = 0; br < brows; ++br) {
        row_block_cols.clear();
        for (uint64_t lr = 0; lr < bs; ++lr) {
            const int32_t r = static_cast<int32_t>(br * bs + lr);
            for (int32_t k = csr.row_offsets[r]; k < csr.row_offsets[r + 1]; ++k) {
                row_block_cols.push_back(static_cast<uint64_t>(csr.column_indices[k]) / bs);
            }
        }
        std::sort(row_block_cols.begin(), row_block_cols.end());
        row_block_cols.erase(std::unique(row_block_cols.begin(), row_block_cols.end()), row_block_cols.end());

        auto diag_it = std::lower_bound(row_block_cols.begin(), row_block_cols.end(), br);
        if (diag_it == row_block_cols.end() || *diag_it != br) {
            throw std::runtime_error("missing diagonal block in BSR conversion at block row " +
                                     std::to_string(br));
        }

        const uint64_t base = bsr.row_offsets[br];
        bsr.diagonal_positions[br] = base + static_cast<uint64_t>(diag_it - row_block_cols.begin());
        bsr.row_offsets[br + 1] = base + static_cast<uint64_t>(row_block_cols.size());
        bsr.column_indices.insert(bsr.column_indices.end(), row_block_cols.begin(), row_block_cols.end());
    }

    bsr.block_nnz = bsr.row_offsets.back();
    bsr.values.assign(static_cast<size_t>(bsr.block_nnz * bs2), 0.0);

    #pragma omp parallel for schedule(dynamic, 128)
    for (uint64_t br = 0; br < brows; ++br) {
        const uint64_t b_begin = bsr.row_offsets[br];
        const uint64_t b_end = bsr.row_offsets[br + 1];
        for (uint64_t lr = 0; lr < bs; ++lr) {
            const int32_t r = static_cast<int32_t>(br * bs + lr);
            for (int32_t k = csr.row_offsets[r]; k < csr.row_offsets[r + 1]; ++k) {
                const uint64_t c = static_cast<uint64_t>(csr.column_indices[k]);
                const uint64_t bc = c / bs;
                const uint64_t lc = c % bs;
                const auto* it = std::lower_bound(bsr.column_indices.data() + b_begin,
                                                  bsr.column_indices.data() + b_end, bc);
                const uint64_t blk_idx = static_cast<uint64_t>(it - bsr.column_indices.data());
                bsr.values[blk_idx * bs2 + lr * bs + lc] = csr.values[k];
            }
        }
    }
    return bsr;
}

inline double true_rel_residual_l2(const CsrMatrix& csr,
                                   const std::vector<double>& rhs,
                                   const std::vector<double>& x) {
    if (x.size() != static_cast<size_t>(csr.rows) || rhs.size() != static_cast<size_t>(csr.rows)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    long double num = 0.0L;
    long double den = 0.0L;
    #pragma omp parallel for reduction(+ : num, den) schedule(static)
    for (int32_t r = 0; r < csr.rows; ++r) {
        long double ax = 0.0L;
        for (int32_t k = csr.row_offsets[r]; k < csr.row_offsets[r + 1]; ++k) {
            ax += static_cast<long double>(csr.values[k]) *
                  static_cast<long double>(x[csr.column_indices[k]]);
        }
        const long double bi = static_cast<long double>(rhs[r]);
        const long double diff = ax - bi;
        num += diff * diff;
        den += bi * bi;
    }
    if (!std::isfinite(static_cast<double>(num)) || !std::isfinite(static_cast<double>(den))) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (den > 0.0L) {
        return static_cast<double>(std::sqrt(num / den));
    }
    return static_cast<double>(std::sqrt(num));
}

inline double median_of(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string json_double(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

inline std::string json_ms(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

}  // namespace bench_io
