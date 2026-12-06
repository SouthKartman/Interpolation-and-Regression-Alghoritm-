import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.integrate import quad


class BaseIntegration:
    """Методы вычислений интеграла + print"""

    def __init__(self,a,b,h):
        self.a = a # Границы по a
        self.b = b # Границы по b
        self.h = h # Шаг интегрирования
        
        
        self.n = int(np.round((b - a) / h)) # Количество шагов 
        self.h = (b - a) / self.n # Центрирование шага по интервалу
        
    def f(self, x): # Заглушка для функции
        raise NotImplementedError("Метод f(x) должен быть переопределен в наследнике!")


    def Method_Newton_Leibnic_value(self): # Заглушка для метода Лейбница
      raise NotImplementedError("Метод Method_Newton_Leibnic_value() должен быть переопределен в наследнике!")

    
    # =========== Методы прямоугольников ===========================
    
    # 0 левый край
    # 0.5 центр
    # 1 правый край
    
    def Method_left_rectangles(self):
        s = 0
        for i in range(self.n):
            x = self.a + i * self.h # Координата левого края каждого отрезка
            s += self.f(x) # берем высоту f(x) этой точке и прибавляем к общей сумме
        return s * self.h # умножается сумма высот на ширину 1-го прямоугольника
    
    def Method_right_rectangles(self):
        s = 0
        for i in range(1, self.n + 1): # Отсчет координаты с правого края (1) 
            x = self.a + i * self.h # (i + 0.5) * self.h сдвиг до середины отрезка
            s += self.f(x)
        return s * self.h # умножается сумма высот на ширину 1-го прямоугольника
    
    def Method_middle_rectangles(self):
        s = 0
        for i in range(self.n):
            x = self.a + (i + 0.5) * self.h 
            s += self.f(x)
        return s * self.h # умножается сумма высот на ширину 1-го прямоугольника

    # ================================================================
    

    def Method_trapezoids(self):
        s = (self.f(self.a) + self.f(self.b)) / 2
        for i in range(1, self.n):
            x = self.a + i * self.h
            s += self.f(x)
        return s * self.h
    
    
    def Method_Simpson(self):
        if self.n % 2 != 0: # Проверка кол-во шагов на четность
            return "Ошибка: для метода Симпсона нужно четное число интервалов!"

        s = self.f(self.a) + self.f(self.b) # берем крайние точки отрезка (границы).
        for i in range(1, self.n): # идем по точкам
            x = self.a + i * self.h
            if i % 2 == 0: # если индекс четный (2, 4, 6...), умножаем высоту на 2.
                s += 2 * self.f(x)
            else: # индекс нечетный - умножаем на 4
                s += 4 * self.f(x)
        return (s * self.h) / 3
    
    def print_results(self):
        exact = self.Method_Newton_Leibnic_value()
        # print("\nЗАДАНИЕ 1: 1/((1+x)*sqrt(x)) на [0.1, 0.9] \n")
        print("\nНьютон-Лейбниц:", round(exact, 4))
        print("Левые:", round(self.Method_left_rectangles(), 4))
        print("Правые:", round(self.Method_right_rectangles(), 4))
        print("Средние:", round(self.Method_middle_rectangles(), 4))
        print("Трапеции:", round(self.Method_trapezoids(), 4))
        print("Симпсон:", self.Method_Simpson())



class Task1_Integration(BaseIntegration):
    """Задание 1. Вариант 5. Интеграл от 1/((1+x)*sqrt(x)) на [0.1, 0.9]"""
    
    def f(self, x):
        return 1 / ((1 + x) * math.sqrt(x))
    
    def Method_Newton_Leibnic_value(self):
        # F(x) = 2 * arctg(sqrt(x))
        F = lambda x: 2 * math.atan(math.sqrt(x))
        return F(self.b) - F(self.a)



    
class Task2_Integration(BaseIntegration):
    """Задание 2. Вариант 2. Интеграл от cos(2x) на a [0, 1] и b [1,2] с шагом h = 0.1"""

    def __init__(self, a, b, h, func_type):
        super().__init__(a, b, h) # Вызываем конструктор базового класса
        self.func_type = func_type
        
    def f(self, x):
        if self.func_type == 'a':
            return 0.37 * math.exp(math.sin(x)) # ФУНКЦИЯ А
        elif self.func_type == 'b':
            return 0.5 * x + x * math.log10(x) # ФУНКЦИЯ Б
        
    def Method_Newton_Leibnic_value(self):
        if self.func_type == 'a':
            # Для функции а первообразная не выражается в элементарных функциях
            # Берем эталон из библиотеки scipy (очень точное численное значение)
            res, _ = quad(self.f, self.a, self.b)
            return res
        elif self.func_type == 'b':
            # Для функции б первообразная вычислена вручную
            F = lambda x: 0.25 * x**2 + (x**2 / 2) * math.log10(x) - x**2 / (4 * math.log(10))
            return F(self.b) - F(self.a)


    
    
    
    
    
    
    

if __name__ == "__main__":
    
    # Задание 1 
    task1 = Task1_Integration(a=0.1, b=0.9, h=0.1)
    print('\nЗадание 1. Вариант 5. Пример: 1 / ((1 + x) * math.sqrt(x)) [0.1;0.9] шаг = 0.1')
    task1.print_results()
    
    
     # Задание 2
    task2_a = Task2_Integration(a = 0, b=1, h = 0.1, func_type='a')
    print('\nЗадание 2. Вариант 2. пример a: 0.37 * math.exp(math.sin(x)) [0.1;0.9]')
    task2_a.print_results();
    
    task2_b = Task2_Integration(a = 1, b=2, h = 0.1, func_type='b')
    print('\nЗадание 2. Вариант 2. пример b: 0.5 * x + x * math.log10(x)')
    task2_b.print_results();
   
    
    