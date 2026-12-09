using System;
using System.IO;
class P {
    static void Main() {
        string path = "D:\\Ekstra\\CLS\\src\\cli\\main.cpp";
        string t = File.ReadAllText(path);
        string oldS = "    std::string out = cls::generate_byte_bigram(args.model, context, gen, &err, &selected);\n    if (!err.empty()) { std::cerr << \"Uretim hatasi: \" << err << \"\\n\"; return 7; }\n    std::cout << \"Secilen blok: \" << (selected.empty() ? \"(bilinmiyor)\" : selected) << \"\\n\";\n    std::cout << \"Yanit: \" << out << \"\\n\";";
        string newS = "    std::string out = cls::generate_byte_bigram(args.model, context, gen, &err, &selected, false);\n    if (!err.empty()) { std::cerr << \"Uretim hatasi: \" << err << \"\\n\"; return 7; }\n    std::cout << \"Secilen blok: \" << (selected.empty() ? \"(bilinmiyor)\" : selected) << \"\\n\";\n    std::cout << \"Yanit: \" << out << \"\\n\";";
        int i = t.IndexOf(oldS);
        if (i < 0) { Console.WriteLine("NOT FOUND"); return; }
        t = t.Substring(0, i) + newS + t.Substring(i + oldS.Length);
        File.WriteAllText(path, t);
        Console.WriteLine("PATCHED");
    }
}