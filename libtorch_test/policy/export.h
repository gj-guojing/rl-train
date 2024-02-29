#ifndef EXPORT_H_
#define EXPORT_H_

#ifndef UNIX

// #define EXPORT
#ifdef EXPORT
#define POLICY_API __declspec(dllexport)
#else
#define POLICY_API __declspec(dllimport)
#endif

#else
#define POLICY_API
#endif 

#endif