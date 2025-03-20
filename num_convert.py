import re
from datetime import datetime
from decimal import *
from typing import Optional


testContext = Context(prec=7, rounding=ROUND_HALF_UP)

class KoConvertNumber():

    def is_date_format(self, number: str):
        if re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}", number):
            return datetime.strptime(number, "%Y.%m.%d")
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", number):
            return datetime.strptime(number, "%Y-%m-%d")
        if re.fullmatch(r"\d{4}년\s*\d{1,2}월\s*\d{1,2}일", number):
            return datetime.strptime(number.replace(" ", ""), "%Y년%m월%d일")
        return None


    def convert_date(self, src_date: datetime, dest_format: str):
        if re.fullmatch(r"\d{1,2}일", dest_format):
            # 14일
            return self.normalize_date(src_date.strftime("%d일"))
        if re.fullmatch(r"\d{4}년\s\d{1,2}월\s\d{1,2}일", dest_format):
            # 2021년 9월 13일
            return self.normalize_date(src_date.strftime("%Y년 %m월 %d일"))
        if re.fullmatch(r"\d{1,2}월\s\d{1,2}일", dest_format):
            # 11월 30일
            return self.normalize_date(src_date.strftime("%m월 %d일"))
        if re.fullmatch(r"\d{4}년", dest_format):
            # 2020년
            return src_date.strftime("%Y년")
        if re.fullmatch(r"\d{4}.\d{1,2}.\d{1,2}", dest_format):
            # 2020.01.01
            return src_date.strftime("%Y.%m.%d")
        raise NotImplementedError("Not implemented yet for {}".format(dest_format))


    def normalize_date(self, text):
        # 정규표현식을 사용하여 연도, 월, 일을 한 자리 숫자로 변환
        pattern = re.compile(r'(\d{4}년\s*)?(0?)(\d{1,2})월\s*(0?)(\d{1,2})일')
        
        def replace_zero(match):
            year = match.group(1) if match.group(1) else ""
            month = str(int(match.group(3)))  # '03' -> '3'
            day = str(int(match.group(5)))  # '04' -> '4'
            return f"{year}{month}월 {day}일"
        
        # 연도, 월, 일 형식 변환
        text = pattern.sub(replace_zero, text)
        
        # 단일 날짜 형식 변환 (예: '04일' -> '4일')
        pattern_day_only = re.compile(r'(0?)(\d{1,2})일')
        
        def replace_day_only(match):
            day = str(int(match.group(2)))  # '04' -> '4'
            return f"{day}일"
        
        # 변환된 결과 반환
        return pattern_day_only.sub(replace_day_only, text)


    def is_amt_format(self, number: str):
        if re.fullmatch(r"\d{1,3}(,\d{3})*", number):
            return int(number.replace(",", ""))
        if re.fullmatch(r"\d+", number):
            return int(number)
        return None


    def convert_amt(self, src_amt: int, dest_format: str):
        if re.fullmatch(r"\d{1,3}(,\d{3})*", dest_format):
            # 1,562,625,000
            return f"{src_amt:,}"
        if re.fullmatch(r"\d+", dest_format):
            # 1234
            return src_amt

        # dest_format에 맞게 반올림
        if dest_format.endswith("억") and src_amt >= 10 ** 8:
            src_amt = int(round(Decimal(src_amt), -8))
        elif dest_format.endswith("만") and src_amt >= 10 ** 4:
            src_amt = int(round(Decimal(src_amt), -4))

        # 3자리 마다 comma(,)가 있는지
        has_comma = "," in dest_format
        # 단위 사이에 공백이 있는지 (에시 : 22억 5000만)
        has_space_between_units = re.match(r"\d*(조|억|만)\s\d*(조|억|만)", dest_format) is not None
        # 단위와 숫자 사이에 공백이 있는지 (예시 : 22 억)
        has_space_between_nu = re.match(r"\d+\s(조|억|만)", dest_format) is not None

        answer = ""
        units = (10 ** 12, "조"), (10 ** 8, "억"), (10 ** 4, "만"), (1, "")
        for base, kor_unit in units:
            cur_amt = src_amt % (base * (10 ** 4)) // base
            if cur_amt == 0:
                continue
            cur_amt_str = f"{cur_amt:,}" if has_comma else str(cur_amt)
            answer += f"{cur_amt_str}{' ' if has_space_between_nu else ''}{kor_unit}"

            if kor_unit and dest_format.endswith(kor_unit):
                break
            if has_space_between_units:
                answer += " "

        return answer.strip()
    

    def is_amt_with_en_format(self, number: str):
        match = re.fullmatch(r"(\d+|\d+\.\d+)\s*(thousand|million|billion|trillion)", number, re.IGNORECASE)
        if match:

            def extract_number_and_unit(input_str):
                num_str, unit_str = input_str.split(" ")
                num_str = num_str.replace(",", "")

                num = float(num_str) # num float
                unit = unit_str.lower()

                if unit == "thousand" or unit == "k":
                    return int(num * 1000)
                elif unit == "million" or unit == "m":
                    return int(num * 1000000)
                elif unit == "billion" or unit == "b":
                    return int(num * 1000000000)
                elif unit == "trillion" or unit == "t":
                    return int(num * 1000000000000)
                else:
                    return int(num)

            final_number = extract_number_and_unit(number)

            return final_number
        
        return None


    def is_decimal_format(self, number: str):
        match = re.fullmatch(r"\d+\.\d+", number)
        if match:
            return number
        return None


    def convert_decimal(self, src_str: str, dest_decimal: str):
        if not re.fullmatch(r"\d+\.\d+", dest_decimal):
            return src_str

        dest = dest_decimal[dest_decimal.find(".") + 1:]

        src_decimal = Decimal(src_str)
        return str(round(src_decimal, len(dest)))


    def is_quarter_format(self, number: str):
        if re.fullmatch("[1-4](Q|분기)", number):
            return None, number[0]

        if re.fullmatch("Q[1-4]", number):
            return None, number[-1]

        match = re.fullmatch(r"(\d{2}|\d{4})\s*(\.|년|\s|-)\s*([1-4])(Q|분기)", number)
        if match:
            year = match.group(1)
            quarter = match.group(3)

            year = int(year)
            if year < 100:
                year += 2000
            return year, quarter

        return None


    def convert_quarter_format(self, year_and_quarter, dest_format: str):
        year, quarter = year_and_quarter
        if re.fullmatch(r"\d분기", dest_format):
            return f"{quarter}분기"
        if re.fullmatch(r"\d{4}년\s\d분기", dest_format):
            return f"{year}년 {quarter}분기" if year else f"{quarter}분기"
        if re.fullmatch(r"\d{2}년\s\d분기", dest_format):
            return f"{year % 100}년 {quarter}분기" if year else f"{quarter}분기"

        raise NotImplementedError("Not implemented year and quarter yet for {}".format(dest_format))


    def convert_number(self, src_number: str, trg_number: str, unit: Optional[int]):
        src_number = src_number.strip()

        try:
            src_date = self.is_date_format(src_number)
            if src_date:
                return self.convert_date(src_date, trg_number)

            src_decimal = self.is_decimal_format(src_number)
            if src_decimal:
                return self.convert_decimal(src_decimal, trg_number)

            src_amt = self.is_amt_format(src_number)
            if src_amt:
                if unit is not None:
                    src_amt = src_amt * unit
                return self.convert_amt(src_amt, trg_number)

            quarter_and_year = self.is_quarter_format(src_number)
            if quarter_and_year:
                return self.convert_quarter_format(quarter_and_year, trg_number)
            
            src_amt_en = self.is_amt_with_en_format(src_number)
            if src_amt_en:
                return self.convert_amt(src_amt_en, trg_number)
            
            raise AssertionError("{}, {}".format(src_number, trg_number))
        
        except AssertionError as e:
            # print(e)
            return src_number


    def find_unit(self, content):
        matches = re.findall(r"(단위\s*:\s*(.*)원)|\(원\)", content)
        if not matches:
            return None
        with_danwi, unit = matches[0]
        if not unit:
            return 1

        if unit == "천":
            return 10 ** 3
        elif unit == "억":
            return 10 ** 8
        elif unit == "백만":
            return 10 ** 6
        raise NotImplementedError("Not implemented unit yet for {}".format(unit))
    

    def get_kor_amount_string(self, num_amount, ndigits_round=0):
        """숫자를 자릿수 한글단위와 함께 리턴한다 """
        assert isinstance(num_amount, int) and isinstance(ndigits_round, int)
        assert num_amount >= 1, '최소 1원 이상 입력되어야 합니다'
        
        ## 일, 십, 백, 천, 만, 십, 백, 천, 억, ... 단위 리스트를 만든다.
        maj_units = ['만', '억', '조', '경', '해', '자', '양', '구', '간', '정', '재', '극'] # 10000 단위
        units     = [' '] # 시작은 일의자리로 공백으로하고 이후 십, 백, 천, 만...
        for mm in maj_units:
            units.extend(['십', '백', '천']) # 중간 십,백,천 단위
            units.append(mm)
        
        list_amount = list(str(round(num_amount, ndigits_round))) # 라운딩한 숫자를 리스트로 바꾼다
        list_amount.reverse() # 일, 십 순서로 읽기 위해 순서를 뒤집는다
        
        str_result = '' # 결과
        num_len_list_amount = len(list_amount)
        
        for i in range(num_len_list_amount):
            str_num = list_amount[i]
            # 만, 억, 조 단위에 천, 백, 십, 일이 모두 0000 일때는 생략
            if num_len_list_amount >= 9 and i >= 4 and i % 4 == 0 and ''.join(list_amount[i:i+4]) == '0000':
                continue
            if str_num == '0': # 0일 때
                if i % 4 == 0: # 4번째자리일 때(만, 억, 조...)
                    str_result = units[i] + str_result # 단위만 붙인다
            elif str_num == '1': # 1일 때
                if i % 4 == 0: # 4번째자리일 때(만, 억, 조...)
                    str_result = str_num + units[i] + str_result # 숫자와 단위를 붙인다
                else: # 나머지자리일 때
                    str_result = units[i] + str_result # 단위만 붙인다
            else: # 2~9일 때
                str_result = str_num + units[i] + str_result # 숫자와 단위를 붙인다
        str_result = str_result.strip() # 문자열 앞뒤 공백을 제거한다 
        if len(str_result) == 0:
            return None
        if not str_result[0].isnumeric(): # 앞이 숫자가 아닌 문자인 경우
            str_result = '1' + str_result # 1을 붙인다
        return str_result # 접미사를 붙인다
    
    def parse_korean_large_number_segment(self, segment):
        units = {"천": 1000, "백": 100, "십": 10}
        num = 0
        current_value = 0
        
        for char in segment:
            if char.isdigit():
                current_value = current_value * 10 + int(char)
            elif char in units:
                if current_value == 0:
                    current_value = 1
                num += current_value * units[char]
                current_value = 0
        num += current_value
        return num

    def parse_korean_large_number(self, text):
        large_units = {"조": 1000000000000, "억": 100000000, "만": 10000}
        total = 0
        segment_value = 0

        for unit, multiplier in large_units.items():
            if unit in text:
                parts = text.split(unit)
                segment_value += self.parse_korean_large_number_segment(parts[0]) * multiplier
                text = parts[1] if len(parts) > 1 else ''
        
        # Handle the remaining part
        if text:
            segment_value += self.parse_korean_large_number_segment(text)
        
        total += segment_value
        return total

    # Adjusted function to handle "1조 6800억 3백만" correctly
    def parse_korean_number(self, text):
        if '만' in text and not any(unit in text for unit in ['조', '억']):
            parts = text.split('만')
            if len(parts) == 2:
                return self.parse_korean_large_number_segment(parts[0]) * 10000 + self.parse_korean_large_number_segment(parts[1])
            else:
                return self.parse_korean_large_number_segment(parts[0]) * 10000
        return self.parse_korean_large_number(text)


class ConvertNumber():
    
    def has_space(self, input_str):
        return ' ' in input_str

    def has_dot(self, input_str):
        return '.' in input_str

    def has_only_chars(self, input_str):
        # 정규 표현식을 사용하여 숫자, 소수점, 쉼표를 제외한 문자만 남기고 제거
        non_digit_chars = re.sub(r'[\d\.,]+', '', input_str)
        # 숫자, 소수점, 쉼표를 제외한 문자열이 있는지 여부를 반환
        return len(non_digit_chars) > 0

    def extract_number_and_unit(self, input_str):
        self.input_str = input_str
        check_lower = True # Million이면 False / million이면 True
        if self.has_space(input_str):
            num_str, unit_str = input_str.split(" ")
            num_str = num_str.replace(",", "")

            num = float(num_str) # num float
            
            check_lower = unit_str.islower()
            unit_str = unit_str.lower()

        elif self.has_only_chars(input_str):
            unit_str = ''.join(re.findall(r'[a-zA-Z]', input_str))
            # 추출된 문자들을 원래 문자열에서 삭제
            num_str = input_str.replace(unit_str, "")
            num = float(num_str)

            unit_str = unit_str.lower()
        else:
            num_str = input_str.replace(",", "")
            num = float(input_str.replace(",", ""))
            unit_str = None
        return num_str, num, unit_str, check_lower

    def apply_unit_conversion(self, num, unit):
        if unit == "thousand" or unit == "k":
            return num * 1000
        elif unit == "million" or unit == "m":
            return num * 1000000
        elif unit == "billion" or unit == "b":
            return num * 1000000000
        elif unit == "trillion" or unit == "t":
            return num * 1000000000000
        else:
            return num

    def final_conversion(self, number):
        
        _, num, unit, _ = self.extract_number_and_unit(number)
        final_num = self.apply_unit_conversion(num, unit)

        return final_num

    def get_length(self, number):
        num_str, _, _, _ = self.extract_number_and_unit(number)

        if self.has_dot(num_str):
            num_str = num_str.replace(".", "")

        num_length = len(num_str)

        return num_length


    def change_label(self, label, number, unit=None):
        # p = r'\d{2,}$'
        # if re.match(p, label) is None:
        number_length = self.get_length(number)
        label = label.replace(",", "")

        if unit is not None:
            label = self.apply_unit_conversion(float(label), unit)
            label = str(label).split('.')[0]

        if self.has_dot(label):
            dot_label = label.replace(".", "")
            label_length = len(dot_label)
        else:
            label_length = len(label)

        label = float(label)
        if number_length - label_length != 0:
            final_label = round(label, number_length - label_length)
        else:
            final_label = label
        # else:
        #     final_label = int(label)

        return final_label
    
    def float_to_string(self, float_num):
        # float 숫자를 문자열로 변환하여 반환
        return str(float_num)


    def compare_values(self, number, label, unit=None):
        try:
            result_number = self.final_conversion(number)
            result_number_str = self.float_to_string(result_number)

            result_label = self.change_label(label, number, unit)
            result_label_str = self.float_to_string(result_label)
        except:
            result_number = number
            result_number_str = self.float_to_string(result_number)

            result_label = label
            result_label_str = self.float_to_string(result_label)

        if result_number_str == result_label_str:
            # print(result_number, "==", result_label)
            return 0 # hallucination False
        else:
            # print(result_number, "!=", result_label)
            return 1


    def find_unit(self, filing_text):
        # 텍스트에서 화폐 단위 찾기
        splitted = filing_text.lower().split('financial statements')

        patient = 0
        for j in range(len(splitted)):
            currency_unit = re.search(r'(thousands|millions|billions)', splitted[j].lower())
            currency_unit = currency_unit.group(1)[:-1] if currency_unit else None
            if currency_unit is not None:
                return currency_unit
            else:
                patient += 1

            if patient == 5:
                return currency_unit

        return currency_unit
    
    def custom_round(self, value, decimals=0):
        multiplier = 10 ** decimals
        return (int(value * multiplier + 0.5) if value > 0 else int(value * multiplier - 0.5)) / multiplier

    def change_readable_num(self, label, number, unit=None):
        try:
            num_str, _, _, check_lower = self.extract_number_and_unit(number)

            def set_label(label, unit):
                label = label.replace(",", "")
                if unit is not None:
                    label = self.apply_unit_conversion(float(label), unit)
                    label = str(label).split('.')[0]

                final_label = float(label)
                return final_label

            final_label = set_label(label, unit)

            def label_with_unit(label, unit=None):
                if unit is not None:
                    if unit == "thousand":
                        return label + ",000"
                    elif unit == "million":
                        return label + ",000,000"
                    elif unit == "billion":
                        return label + ",000,000,000"
                    elif unit == "trillion":
                        return label + ",000,000,000,000"
                    else:
                        return label
                return label

            def get_decimal_places(num):
                if '.' in num:
                    return len(num.split('.')[1])
                return 0

            decimal_places = get_decimal_places(num_str)

            def format_with_decimal_places(num, decimal_places):
                rounded_num = self.custom_round(num, decimal_places)
                format_str = f"{{:.{decimal_places}f}}"
                return format_str.format(rounded_num)

            if self.has_space(number):
                if 1_000 <= final_label <= 999_999:
                    num_reverted = final_label / 1_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    if float(readable_num) == 0:
                        readable_num = label_with_unit(label, unit)
                    else:
                        if check_lower == False:
                            readable_num += " Million"
                        else:
                            readable_num += " million"

                    return readable_num
                elif 1_000_000 <= final_label <= 999_999_999:
                    num_reverted = final_label / 1_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    if check_lower == False:
                        readable_num += " Million"
                    else:
                        readable_num += " million"
                    
                    return readable_num
                elif 1_000_000_000 <= final_label <= 999_999_999_999:
                    num_reverted = final_label / 1_000_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    if check_lower == False:
                        readable_num += " Billion"
                    else:
                        readable_num += " billion"

                    return readable_num
                elif 1_000_000_000_000 <= final_label:
                    num_reverted = final_label / 1_000_000_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    if check_lower == False:
                        readable_num += " Trillion"
                    else:
                        readable_num += " trillion"

                    return readable_num
                else:
                    readable_num = label
                    return readable_num
            elif self.has_only_chars(number):
                if 1_000 <= final_label <= 999_999:
                    num_reverted = final_label / 1_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    readable_num += "K"

                    return readable_num
                elif 1_000_000 <= final_label <= 999_999_999:
                    num_reverted = final_label / 1_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    readable_num += "M"
                    
                    return readable_num
                elif 1_000_000_000 <= final_label <= 999_999_999_999:
                    num_reverted = final_label / 1_000_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    readable_num += "B"

                    return readable_num
                elif 1_000_000_000_000 <= final_label:
                    num_reverted = final_label / 1_000_000_000_000
                    readable_num = format_with_decimal_places(num_reverted, decimal_places)
                    readable_num += "T"

                    return readable_num
                else:
                    readable_num = label

                    return readable_num

            elif self.has_dot(number):
                readable_num = label

                return readable_num
            else:
                if len(label) == len(number):
                    readable_num = label
                else: 
                    readable_num = label_with_unit(label, unit)

                return readable_num

                # readable_num = human_readable.int_word(final_label, formatting=0)

        except:
            readable_num = label
            print("Exception")
            print(f"label : {label}")
            print(f"number: {number}")

        return readable_num

