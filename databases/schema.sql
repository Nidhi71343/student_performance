-- Reference SQLite schema matching the current pandas-loaded analytical tables.
-- The pipeline recreates these tables from analytical CSVs and adds the indexes below.

CREATE TABLE IF NOT EXISTS student_performance_mat (
    school TEXT, sex TEXT, age INTEGER, address TEXT, famsize TEXT, Pstatus TEXT,
    Medu INTEGER, Fedu INTEGER, Mjob TEXT, Fjob TEXT, reason TEXT, guardian TEXT,
    traveltime INTEGER, studytime INTEGER, failures INTEGER, schoolsup TEXT,
    famsup TEXT, paid TEXT, activities TEXT, nursery TEXT, higher TEXT,
    internet TEXT, romantic TEXT, famrel INTEGER, freetime INTEGER, goout INTEGER,
    Dalc INTEGER, Walc INTEGER, health INTEGER, absences INTEGER, G1 INTEGER,
    G2 INTEGER, G3 INTEGER, average_grade REAL, performance_category TEXT,
    absence_category TEXT
);

CREATE TABLE IF NOT EXISTS student_performance_por (
    school TEXT, sex TEXT, age INTEGER, address TEXT, famsize TEXT, Pstatus TEXT,
    Medu INTEGER, Fedu INTEGER, Mjob TEXT, Fjob TEXT, reason TEXT, guardian TEXT,
    traveltime INTEGER, studytime INTEGER, failures INTEGER, schoolsup TEXT,
    famsup TEXT, paid TEXT, activities TEXT, nursery TEXT, higher TEXT,
    internet TEXT, romantic TEXT, famrel INTEGER, freetime INTEGER, goout INTEGER,
    Dalc INTEGER, Walc INTEGER, health INTEGER, absences INTEGER, G1 INTEGER,
    G2 INTEGER, G3 INTEGER, average_grade REAL, performance_category TEXT,
    absence_category TEXT
);

CREATE INDEX IF NOT EXISTS idx_student_performance_mat_g3
    ON student_performance_mat (G3);
CREATE INDEX IF NOT EXISTS idx_student_performance_mat_absences
    ON student_performance_mat (absences);
CREATE INDEX IF NOT EXISTS idx_student_performance_mat_performance_category
    ON student_performance_mat (performance_category);
CREATE INDEX IF NOT EXISTS idx_student_performance_por_g3
    ON student_performance_por (G3);
CREATE INDEX IF NOT EXISTS idx_student_performance_por_absences
    ON student_performance_por (absences);
CREATE INDEX IF NOT EXISTS idx_student_performance_por_performance_category
    ON student_performance_por (performance_category);

-- Example queries:
-- SELECT performance_category, COUNT(*) FROM student_performance_mat
-- GROUP BY performance_category ORDER BY performance_category;
-- SELECT AVG(G3), AVG(absences) FROM student_performance_por;