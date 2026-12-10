-- Performance category distribution for Mathematics.
SELECT performance_category, COUNT(*) AS student_count
FROM student_performance_mat
GROUP BY performance_category
ORDER BY CASE performance_category
    WHEN 'Low' THEN 1 WHEN 'Average' THEN 2 WHEN 'Good' THEN 3 ELSE 4
END;

-- Compare average final grade and absences by subject.
SELECT 'Mathematics' AS subject,
       COUNT(*) AS student_count,
       ROUND(AVG(G3), 2) AS average_final_grade,
       ROUND(AVG(absences), 2) AS average_absences
FROM student_performance_mat
UNION ALL
SELECT 'Portuguese', COUNT(*), ROUND(AVG(G3), 2), ROUND(AVG(absences), 2)
FROM student_performance_por;

-- Students below the project's descriptive grade threshold.
-- This is not a dropout prediction.
SELECT school, sex, age, studytime, failures, absences, G1, G2, G3
FROM student_performance_mat
WHERE G3 < 10
ORDER BY G3, absences DESC;