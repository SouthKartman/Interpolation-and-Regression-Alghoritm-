import numpy as np
import matplotlib.pyplot as plt

# Задание 1 - variant 3

# Глобальные массивы координат точек
# x_v3 = np.array([5.85, 5.70, 5.52, 5.36, 5.19, 5.03, 4.86, 4.84, 4.83, 4.81, 4.79, 4.78, 4.76])
# y_v3 = np.array([-44.2, -44.6, -44.7, -44.8, -45.0, -45.2, -45.4, -45.5, -45.6, -45.8, -45.9, -46.0, -46.2])

class RegrssionAnalysis:

    def __init__(self, x, y):
        
        # массив координат точек (y и x)
        self.x = np.array(x)
        self.y = np.array(y)
        
        self.n = len(x) # кол-во именно точек
        
        self.a0 = 0.0 # точка пересечения оси y
        self.a1 = 0.0 # это наклон прямой (коэффициент регрессии).

        self.r = 0.0 # Коэфициент корреляции - насколько сильно X и Y связаны друг с другом. Если r близок к −1 или 1, значит, точки вытянуты вдоль прямой.
        self.r2 = 0.0 # квадрат коэфициента -  показывает на сколько описан разброс точек (входит в промежуток)
        
        
        
    def fit(self):
        """Вычисление коэффициентов регрессии методом наименьших квадратов (МНК)."""
        
        # методом наименьших квадратов - сумма всех эл массива
        sum_x = np.sum(self.x)
        sum_y = np.sum(self.y)
        sum_x2 = np.sum(self.x**2)
        sum_xy = np.sum(self.x * self.y)
        
        # Ключевые формулы регрессии (4.8) и (4.9) из методички
        self.a1 = (self.n * sum_xy - sum_x * sum_y) / (self.n * sum_x2 - sum_x**2)
        self.a0 = (sum_y - self.a1 * sum_x) / self.n
        
        # Коэффициенты корреляции и детерминации 4.10
        self.r = (self.n * sum_xy - sum_x * sum_y) / np.sqrt( # показывает, насколько сильно точки "прилипли" к прямой
            (self.n * sum_x2 - sum_x**2) * (self.n * np.sum(self.y**2) - sum_y**2)
        )
        self.r2 = self.r ** 2
        
        
        
    
    def check_significance(self):
        """Проверка значимости по t-критерию Стьюдента и F-критерию Фишера."""
        
        y_pred = self.a0 + self.a1 * self.x # y предсказание по которой идет прямая
        
        # погрешность - (насколько сильно точки массива отличаются от предсказании прямой) 
        sigma_ost = np.sqrt(np.sum((self.y - y_pred)**2) / (self.n - 2)) # обычное выборочное СКО для переменной X (показывает разброс значений X относительно среднего -x
        sigma_x = np.std(self.x, ddof=1) # остаточное СКО *Средний коэф отклонения (стандартная ошибка регрессии). Оно показывает средний разброс реальных точек Y относительно предсказанной линии тренда (y_pred).
        
        # t-статистика для a1 и a0 (формулы 4.11 и 4.12)
        t_a1 = abs(self.a1) * np.sqrt(self.n - 2) / sigma_ost * sigma_x
        t_a0 = abs(self.a0) * np.sqrt(self.n - 2) / sigma_ost
        
        # t_крит берем из распределения Стьюдента
        
        # Степени свободы (v = n - 2)
        v = self.n - 2
        
        # Значения из таблицы
        t_table = {
            1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 
            6: 2.45, 7: 2.37, 8: 2.31, 9: 2.26, 10: 2.23,
            15: 2.13, 20: 2.09
        }
        
        t_crit = t_table.get(v, 2.20) 
        
        # F-критерий Фишера
        F_rasch = (self.r2 / (1 - self.r2)) * (self.n - 2) # координаты точек * (кол-ов точек - 2) ======== это бо'льшая дисперсия отрезка полотна делится на малую
        
        return {
            't_a1': t_a1, 't_a0': t_a0, 't_crit': t_crit,
            'F_rasch': F_rasch, 'is_a1_sig': t_a1 > t_crit, 'is_a0_sig': t_a0 > t_crit
        }

        
    def print_report(self):
         """Вывод отчета в консоль (в стиле скриншота)."""
         print("1) ПОСТРОЕНИЕ ГРАФИКА ИСХОДНЫХ ДАННЫХ:")
         print("   - График построен (см. окно с графиком)")
         
         print("\n2) ВЫБОР ВИДА ФУНКЦИИ РЕГРЕССИИ:")
         print("   - Выбрана линейная функция: Y = a0 + a1*X (уравнение прямой)")
         
         print("\n3) ОПРЕДЕЛЕНИЕ КОЭФФИЦИЕНТОВ МЕТОДОМ НАИМЕНЬШИХ КВАДРАТОВ:")
         print(f"   - Уравнение регрессии: Y = {self.a0:.4f} + {self.a1:.4f} * X")
         print(f"   - Коэффициент a0 = {self.a0:.4f}")
         print(f"   - Коэффициент a1 = {self.a1:.4f}")
         
         print("\n4) ОЦЕНКА СИЛЫ РЕГРЕССИОННОЙ ЗАВИСИМОСТИ:")
         print(f"   - Коэффициент корреляции Пирсона (r) = {self.r:.4f}")
         print(f"   - Коэффициент детерминации (R²) = {self.r2:.4f}")
         print(f"   - Доля объясненной дисперсии = {self.r2*100:.2f}%")
         
         # Оценка тесноты связи
         if abs(self.r) >= 0.7:
             char = "сильная"
         elif abs(self.r) >= 0.5:
             char = "умеренная"
         elif abs(self.r) >= 0.3:
             char = "слабая"
         else:
             char = "практически отсутствует"
         print(f"   - Характер связи: {char}")
         
         print("\n5) ПРОГНОЗИРОВАНИЕ:")
         if self.r2 >= 0.75:
             print(f"   - R² = {self.r2*100:.2f}% >= 75%, модель ПРИГОДНА для прогнозирования")
         else:
             print(f"   - R² = {self.r2*100:.2f}% < 75%, модель НЕ пригодна для прогнозирования")
             print("   - Рекомендуется выбрать другую функцию регрессии")
             
         # Дополнительный блок по критериям значимости
         sig = self.check_significance()
         print("\n6) ПРОВЕРКА ЗНАЧИМОСТИ (ДОПОЛНИТЕЛЬНО):")
         print(f"   - t-критерий для a1: {sig['t_a1']:.2f} (t_крит={sig['t_crit']}) -> {'значим' if sig['is_a1_sig'] else 'незначим'}")
         print(f"   - t-критерий для a0: {sig['t_a0']:.2f} (t_крит={sig['t_crit']}) -> {'значим' if sig['is_a0_sig'] else 'незначим'}")
         print(f"   - F-критерий Фишера: {sig['F_rasch']:.2f} (F_крит=4.84)")
        
    def plot(self):
        y_pred = self.a0 + self.a1 * self.x
        plt.figure(figsize=(8, 5))
        plt.scatter(self.x, self.y, color='red', label='Опытные данные')
        plt.plot(self.x, y_pred, color='blue', label=f'Линия регрессии\ny={self.a0:.2f}+({self.a1:.2f})x')
        plt.title('Линейная регрессия (Вариант 3)')
        plt.xlabel('X (Независимая переменная)')
        plt.ylabel('Y (Зависимая переменная)')
        plt.legend()
        plt.grid(True)
        plt.show()



class Interpolation:
    """Класс для интерполяции данных методами Лагранжа и Ньютона."""
    
    def __init__(self,x,y):
        self.x = np.array(x);
        self.y = np.array(y);
    
    def InterplationLagrange(self,x_val):
        """Интерполяционный полином Лагранжа."""
        n = len(self.x)
        result = 0.0
        
        # Lagrange: Накапливаем циклом по кол-ву точек формулу-сумму которая построит прямую 
        for i in range(n):
            term = self.y[i] # # Для каждой точки берем её Y и начинаем умножать на дроби
            for j in range(n):
                if i != j:
                    term *= (x_val - self.x[j]) / (self.x[i] - self.x[j]) # дробь строящая полином (шахматную карту) 0 и 1 по которым строится прямая
            result += term
        return result
    
    # РАЗОБРАТЬСЯ как работает InterpolitionNewton (как таблица изображаюшая треугольник переверная с слева (основание) на право (конец))
    
    def InterpolitionNewton(self, x_val):
        """Интерполяционный полином Ньютона (через разделенные разности)."""
        n = len(self.x)
        
        # Создаем матрицу из нулей
        div_diff = np.zeros((n, n)) 
        
        # В первый столбец записываем исходные Y
        div_diff[:, 0] = self.y
        
        for j in range(1, n):
            for i in range(n - j):
                # Вычитаем два соседних значения из прошлого столбца и делим на разность X
                div_diff[i, j] = (div_diff[i+1, j-1] - div_diff[i, j-1]) / (self.x[i+j] - self.x[i])
            
        # Сохраняем таблицу в атрибут класса, чтобы потом её распечатать
        self.div_diff_table = div_diff     
        
        # ЭТАП 2: Вычисляем значение по формуле Ньютона
        result = div_diff[0, 0] # Первое слагаемое — это y0
        product_term = 1.0
        
        # Формула полинома Ньютона
        for j in range(1, n):
            # Накапливаем произведение (x - x0)*(x - x1)...
            product_term *= (x_val - self.x[j-1])
            # Умножаем на разделенную разность и прибавляем
            result += div_diff[0, j] * product_term
        
        return result
    
    def print_report(self, x_target):
        """Вывод отчета по интерполяции."""
        print("ЧАСТЬ 2. ИНТЕРПОЛЯЦИЯ (Вариант 15: T = 208 C)")
        print(f"Ищем значение Q при T = {x_target} °C")
        
        # Вызываем методы, чтобы они посчитали И построили таблицу
        res_newton = self.InterpolitionNewton(x_target)
        self.print_diff_table()
        res_lagrange = self.InterplationLagrange(x_target)
        
        # ПРОСТО ВЫВОДИМ ПЕРЕМЕННЫЕ
        print(f"\nРезультат по методу Лагранжа: Q = {res_lagrange:.4f} кДж/кг")
        print(f"Результат по методу Ньютона:  Q = {res_newton:.4f} кДж/кг")
        print("\n(Значения совпадают, так как оба метода дают один и тот же полином)")





    def print_diff_table(self):
       """Таблица разделенных разностей."""
       print("\n --- ТАБЛИЦА РАЗДЕЛЕННЫХ РАЗНОСТЕЙ ---\n ")
       n = len(self.x)
       
       # Формируем заголовок
       header = f"{'i':<3} | {'x':<8} | {'y (f[x])':<10} |"
       for j in range(1, n):
           header += f" {'Разн. ' + str(j):<12} |"
       print(header)
       print("-" * len(header))
       
       # Выводим строки
       for i in range(n):
           row = f"{i:<3} | {self.x[i]:<8.2f} | {self.div_diff_table[i, 0]:<10.4f} |"
           for j in range(1, n):
               if i < n - j:
                   # Если разность существует, выводим число
                   row += f" {self.div_diff_table[i, j]:<12.4f} |"
               else:
                   # Если нет (пустая ячейка), выводим пустоту
                   row += f" {'':<12} |"
           print(row)
       print("-" * len(header))
        
        
        
# ================================= Start ================================================

if __name__ == "__main__":
   
    # Задание 1 Варианта 3 (Аппроксимация)
    
    x_reg = [5.85, 5.70, 5.52, 5.36, 5.19, 5.03, 4.86, 4.84, 4.83, 4.81, 4.79, 4.78, 4.76]
    y_reg = [-44.2, -44.6, -44.7, -44.8, -45.0, -45.2, -45.4, -45.5, -45.6, -45.8, -45.9, -46.0, -46.2]

    # Работа с регрессией
    reg_model = RegrssionAnalysis(x_reg, y_reg)
    reg_model.fit()
    reg_model.print_report()
    reg_model.plot()
    
    # Задание 2 Вариант 15
    
    x_int = [200, 210, 220, 230] # Температура T, °C
    y_int = [1939.0, 1898.6, 1856.2, 1811.4] # Удельная теплота Q, кДж/кг
    x_target = 208 # Значение из 15 варианта
    
     # Работа с интерполяцией
    interp_model = Interpolation(x_int, y_int)
    interp_model.print_report(x_target)
